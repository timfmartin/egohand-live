"""Feed egohand-live's tracked hands into NVIDIA's CloudXR OpenXR runtime as push devices.

    egohand-live synthetic --publish "tcp://*:5555"        # or: egohand-live run ... --publish
    egohand-live openxr-push --connect tcp://localhost:5555

Each tracked hand becomes an OpenXR push device (``XR_NVX1_device_interface_base``) that
carries ``XR_EXT_hand_tracking`` joints. Isaac Teleop's ``HandTracker``, and so every Isaac
Lab task that reads hands through ``HandsSource``, then sees the camera hands as if a headset
tracked them. No headset or XR client is involved: the runtime runs with an emulated device
profile (``configs/cloudxr/egohand-standalone.env``) that accepts push devices.

Frames:

    hands message   OpenCV camera frame (x right, y down, z forward) + T_world_camera
    desk (world)    x right, y away from the operator, z up, desk surface at z = 0
    OpenXR STAGE    x right, y up, z toward the operator

    p_stage = R_yaw @ R_STAGE_DESK @ p_desk + offset

Behaviour:

* pushes on message arrival (no fixed rate; the runtime hands out the newest sample as is);
* per hand, pushes ``jointCount = 0`` (inactive) once its newest data is older than
  ``--stale-after``, since the runtime itself never times a hand out;
* waits for the runtime, and reconnects with backoff when it is not there yet, restarts or
  reports instance / session loss (new OpenXR session + new push devices);
* SIGINT / SIGTERM: deactivates both hands, destroys the devices and closes the session.

The pure math (placement, staleness, backoff, env parsing) needs only numpy and scipy, so the
tests run anywhere. The OpenXR part needs ``isaacteleop`` (bundled with Isaac Sim 6); when it
is missing, ``egohand-live openxr-push`` re-runs itself under ``$ISAACSIM_PATH/python.sh``.
"""

from __future__ import annotations

import contextlib
import ctypes as C
import logging
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("egohand_live.openxr_push")

# ---------------------------------------------------------------------------------------
# Placement: desk -> OpenXR STAGE (pure numpy, tested)
# ---------------------------------------------------------------------------------------

# Desk x right -> STAGE x right; desk y away -> STAGE -z (forward); desk z up -> STAGE y up.
R_STAGE_DESK = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
# Where the desk origin lands in STAGE. Tuned on IsaacContrib-PickPlace-GR1T2-Abs, whose XR
# anchor is the identity (STAGE -> world is x, -z, y; world = desk + (0, 0.10, 1.0)): the desk
# surface lands on the table top (~1.0 m) and the usual hand area (desk y 0.2-0.4 m) at world
# y 0.3-0.5, between the robot's idle wrists (y 0.25) and the objects (y 0.45-0.5).
DEFAULT_STAGE_OFFSET = (0.0, 1.0, -0.10)
# Desk point the optional motion scale is about (centre of the usual hand workspace).
DEFAULT_SCALE_CENTRE = (0.0, 0.30, 0.10)
WRIST = 1  # XR_HAND_JOINT_WRIST_EXT
NUM_JOINTS = 26


@dataclass(frozen=True)
class Placement:
    """Where the desk lands in the OpenXR STAGE space.

    offset:  STAGE position (m) of the desk origin.
    yaw_deg: rotation of the desk about the vertical axis, counter-clockwise seen from above,
             applied before ``offset``.
    scale:   wrist motion scale about ``centre`` (desk frame, m). Each hand is translated
             rigidly, so finger lengths and hand shape stay real size.
    hand_height: per-hand height correction (m, desk frame) for (left, right), added first.
             Monocular depth can see one hand consistently higher than the other; with a
             flat hand resting on the desk, both should read the same height.
    """

    offset: tuple[float, float, float] = DEFAULT_STAGE_OFFSET
    yaw_deg: float = 0.0
    scale: float = 1.0
    centre: tuple[float, float, float] = DEFAULT_SCALE_CENTRE
    hand_height: tuple[float, float] = (0.0, 0.0)

    def rotation(self) -> np.ndarray:
        """3x3 rotation STAGE <- desk."""
        a = np.radians(self.yaw_deg)
        c, s = np.cos(a), np.sin(a)
        r_yaw = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])  # about STAGE +y (up)
        return r_yaw @ R_STAGE_DESK


def hand_to_stage(positions_cam, quats_cam_xyzw, T_world_camera, placement: Placement, side: str | None = None):
    """One hand's OpenXR-26 joints, camera frame -> STAGE.

    Args:
        positions_cam: (26, 3) joint positions in the OpenCV camera frame (m).
        quats_cam_xyzw: (26, 4) joint orientations (XYZW) in the camera frame.
        T_world_camera: 4x4 camera pose in the desk frame.
        placement: desk -> STAGE placement.
        side: "left" / "right" for the placement's per-hand height correction (None: none).

    Returns:
        positions (26, 3) and orientations XYZW (26, 4) in STAGE, float32. Rotating the
        joint frames rigidly keeps the OpenXR joint convention (+Y dorsal, -Z distal).
    """
    from scipy.spatial.transform import Rotation  # lazy: keeps `egohand-live --help` fast

    T = np.asarray(T_world_camera, np.float64).reshape(4, 4)
    p = np.asarray(positions_cam, np.float64).reshape(NUM_JOINTS, 3) @ T[:3, :3].T + T[:3, 3]  # desk
    if side is not None:
        p[:, 2] += placement.hand_height[0 if side == "left" else 1]
    if placement.scale != 1.0:
        c = np.asarray(placement.centre, np.float64)
        wrist = p[WRIST]
        p = p + (c + placement.scale * (wrist - c) - wrist)
    R = placement.rotation()
    p_stage = p @ R.T + np.asarray(placement.offset, np.float64)
    q = Rotation.from_quat(np.asarray(quats_cam_xyzw, np.float64).reshape(NUM_JOINTS, 4))
    q_stage = (Rotation.from_matrix(R @ T[:3, :3]) * q).as_quat()
    return p_stage.astype(np.float32), q_stage.astype(np.float32)


class HandStaleness:
    """Per-hand freshness. A hand that was pushed expires once its newest data is older than
    ``stale_after`` seconds; the caller then pushes ``jointCount = 0`` and calls
    :meth:`deactivated`. Times are monotonic seconds."""

    def __init__(self, sides, stale_after: float):
        self.stale_after = float(stale_after)
        self.last = {s: None for s in sides}
        self.active = {s: False for s in sides}

    def pushed(self, side: str, now: float) -> None:
        self.last[side] = now
        self.active[side] = True

    def expired(self, now: float) -> list[str]:
        """Active hands whose newest data is older than ``stale_after``."""
        return [s for s, on in self.active.items() if on and now - self.last[s] > self.stale_after]

    def deactivated(self, side: str) -> None:
        self.active[side] = False

    def reset(self) -> None:
        """Forget everything (new push devices start inactive)."""
        for s in self.active:
            self.active[s], self.last[s] = False, None


class Backoff:
    """Exponential retry delay: ``initial``, doubling up to ``maximum``; ``reset`` on success."""

    def __init__(self, initial: float = 0.5, maximum: float = 5.0, factor: float = 2.0):
        self.initial, self.maximum, self.factor = initial, maximum, factor
        self.delay, self.next_t = initial, 0.0

    def ready(self, now: float) -> bool:
        return now >= self.next_t

    def failed(self, now: float) -> float:
        """Schedule the next attempt; returns the delay used."""
        d = self.delay
        self.next_t = now + d
        self.delay = min(self.delay * self.factor, self.maximum)
        return d

    def reset(self) -> None:
        self.delay, self.next_t = self.initial, 0.0


def read_runtime_env(path) -> dict[str, str]:
    """Parse the ``export KEY=value`` file the CloudXR runtime writes (``<install>/run/cloudxr.env``)."""
    env = {}
    for line in Path(path).expanduser().read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ")
        key, sep, value = line.partition("=")
        if not sep or not key.strip():
            continue
        parts = shlex.split(value)
        env[key.strip()] = parts[0] if parts else ""
    return env


def push_devices_enabled(env: dict[str, str]) -> bool:
    """Whether a runtime env enables push devices (CloudXR defaults to on)."""
    return env.get("NV_CXR_ENABLE_PUSH_DEVICES", "true").strip().lower() not in ("0", "false", "no", "off")


def runtime_listening(env: dict[str, str], env_path) -> tuple[bool, str]:
    """Whether a CloudXR runtime is serving the run directory of ``env``.

    Same liveness probe as isaacteleop's CloudXRLauncher: connect to the runtime's IPC socket.
    Skipping instance creation while it fails keeps the OpenXR loader's error banners out of
    the log when the env file is stale (runtime stopped) or not written yet.
    """
    run_dir = Path(env.get("NV_CXR_RUNTIME_DIR") or Path(env_path).expanduser().parent)
    sock_path = run_dir / "ipc_cloudxr"
    if not sock_path.exists():
        return False, f"no runtime socket in {run_dir} (not started yet?)"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            sock.connect(str(sock_path))
    except OSError as e:
        return False, f"runtime socket {sock_path} refuses connections ({e.__class__.__name__}; stopped?)"
    return True, "listening"


def parse_vec3(text: str) -> tuple[float, float, float]:
    vals = [float(v) for v in text.replace(" ", "").split(",")]
    if len(vals) != 3:
        raise ValueError(f"expected X,Y,Z, got {text!r}")
    return tuple(vals)


# ---------------------------------------------------------------------------------------
# Running under Isaac Sim's Python
# ---------------------------------------------------------------------------------------

_REEXEC_ENV = "EGOHAND_OPENXR_PUSH_PARENT"  # set in the child: the launcher's PID


def isaacteleop_available() -> bool:
    try:
        import isaacteleop.oxr  # noqa: F401
    except ImportError:
        return False
    return True


def run_under_isaacsim(argv: list[str]) -> int:
    """Run ``egohand-live <argv>`` under ``$ISAACSIM_PATH/python.sh`` (default ~/isaacsim) with
    this repo and ``third_party/isaac_pydeps`` on PYTHONPATH; returns its exit code.

    python.sh is a bash wrapper that does not exec Python, so the child runs in its own process
    group and SIGINT / SIGTERM / SIGHUP are forwarded to the whole group (bash and Python); the
    launcher then waits for the group to finish its cleanup.
    """
    if os.environ.get(_REEXEC_ENV):
        raise SystemExit(f"isaacteleop is not importable by {sys.executable} either")
    isaacsim = Path(os.environ.get("ISAACSIM_PATH", "~/isaacsim")).expanduser()
    python_sh = isaacsim / "python.sh"
    if not python_sh.is_file():
        raise SystemExit(
            f"openxr-push needs isaacteleop (bundled with Isaac Sim 6), which this Python lacks, and "
            f"{python_sh} does not exist: set ISAACSIM_PATH to your Isaac Sim folder"
        )
    repo = Path(__file__).resolve().parents[1]
    paths = [str(repo)]
    if (repo / "third_party" / "isaac_pydeps").is_dir():
        paths.append(str(repo / "third_party" / "isaac_pydeps"))
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), **{_REEXEC_ENV: str(os.getpid())})
    env.pop("VIRTUAL_ENV", None)
    log.info("isaacteleop is not importable here; running under %s", python_sh)
    proc = subprocess.Popen([str(python_sh), "-m", "egohand_live.cli", *argv], env=env, start_new_session=True)

    def forward(sig, _frame):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, forward)
    rc = proc.wait()
    deadline = time.monotonic() + 15.0  # bash may exit (SIGTERM) before Python has cleaned up
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    return rc


# ---------------------------------------------------------------------------------------
# OpenXR: ctypes mirrors of XR_NVX1_device_interface_base / XR_EXT_hand_tracking
# ---------------------------------------------------------------------------------------

XrResult = C.c_int32
XrHandle = C.c_uint64
XrTime = C.c_int64

XR_EXTENSIONS = ("XR_NVX1_device_interface_base", "XR_EXT_hand_tracking", "XR_KHR_convert_timespec_time")
XR_ALL_LOCATION_FLAGS = 0xF  # orientation + position, valid + tracked
XR_HAND_LEFT_EXT, XR_HAND_RIGHT_EXT = 1, 2
XR_HAND_JOINT_SET_DEFAULT_EXT = 0
XR_TYPE_PUSH_DEVICE_CREATE_INFO_NV = 1000527001
XR_TYPE_PUSH_DEVICE_HAND_TRACKING_INFO_NV = 1000527003
XR_TYPE_PUSH_DEVICE_HAND_TRACKING_DATA_NV = 1000527004
XR_TYPE_EVENT_DATA_BUFFER = 16
XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING = 17
XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED = 18
XR_SESSION_STATE_LOSS_PENDING, XR_SESSION_STATE_EXITING = 7, 8
XR_EVENT_UNAVAILABLE = 4
_XR_ERRORS = {
    -1: "VALIDATION_FAILURE", -2: "RUNTIME_FAILURE", -6: "INITIALIZATION_FAILED", -7: "FUNCTION_UNSUPPORTED",
    -8: "FEATURE_UNSUPPORTED", -9: "EXTENSION_NOT_PRESENT", -10: "LIMIT_REACHED", -12: "HANDLE_INVALID",
    -13: "INSTANCE_LOST", -17: "SESSION_LOST", -35: "FORM_FACTOR_UNAVAILABLE", -51: "RUNTIME_UNAVAILABLE",
}  # fmt: skip


class XrQuaternionf(C.Structure):
    _fields_ = [("x", C.c_float), ("y", C.c_float), ("z", C.c_float), ("w", C.c_float)]


class XrVector3f(C.Structure):
    _fields_ = [("x", C.c_float), ("y", C.c_float), ("z", C.c_float)]


class XrPosef(C.Structure):
    _fields_ = [("orientation", XrQuaternionf), ("position", XrVector3f)]


class XrHandJointLocationEXT(C.Structure):
    _fields_ = [("locationFlags", C.c_uint64), ("pose", XrPosef), ("radius", C.c_float)]


# numpy view of XrHandJointLocationEXT[26], so a push fills the buffer without a Python loop
_JOINT_DTYPE = np.dtype([("flags", "<u8"), ("quat", "<f4", 4), ("pos", "<f4", 3), ("radius", "<f4")])
assert C.sizeof(XrHandJointLocationEXT) == _JOINT_DTYPE.itemsize == 40


class XrUuid(C.Structure):
    _fields_ = [("data", C.c_uint8 * 16)]


class XrPushDeviceCreateInfoNV(C.Structure):
    _fields_ = [
        ("type", C.c_int32),
        ("next", C.c_void_p),
        ("baseSpace", XrHandle),
        ("deviceTypeUuid", XrUuid),
        ("deviceTypeUuidValid", C.c_uint32),
        ("deviceUuid", XrUuid),
        ("deviceUuidValid", C.c_uint32),
        ("localizedName", C.c_char * 256),
        ("serial", C.c_char * 256),
    ]


class XrPushDeviceHandTrackingInfoNV(C.Structure):
    _fields_ = [("type", C.c_int32), ("next", C.c_void_p), ("hand", C.c_int32), ("jointSet", C.c_int32)]


class XrPushDeviceHandTrackingDataNV(C.Structure):
    _fields_ = [
        ("type", C.c_int32),
        ("next", C.c_void_p),
        ("timestamp", XrTime),
        ("jointCount", C.c_uint32),
        ("jointLocations", C.POINTER(XrHandJointLocationEXT)),
    ]


class Timespec(C.Structure):
    _fields_ = [("tv_sec", C.c_long), ("tv_nsec", C.c_long)]


class XrEventDataSessionStateChanged(C.Structure):
    _fields_ = [("type", C.c_int32), ("next", C.c_void_p), ("session", XrHandle), ("state", C.c_int32),
                ("time", XrTime)]  # fmt: skip


PFN_xrVoidFunction = C.CFUNCTYPE(None)
PFN_xrGetInstanceProcAddr = C.CFUNCTYPE(XrResult, XrHandle, C.c_char_p, C.POINTER(PFN_xrVoidFunction))
_SIGNATURES = {
    "xrCreatePushDeviceNV": (XrHandle, C.POINTER(XrPushDeviceCreateInfoNV), C.c_void_p, C.POINTER(XrHandle)),
    "xrDestroyPushDeviceNV": (XrHandle,),
    "xrPushDevicePushHandTrackingNV": (XrHandle, C.POINTER(XrPushDeviceHandTrackingDataNV)),
    "xrConvertTimespecTimeToTimeKHR": (XrHandle, C.POINTER(Timespec), C.POINTER(XrTime)),
    "xrPollEvent": (XrHandle, C.c_void_p),
}


class XrError(RuntimeError):
    def __init__(self, func: str, code: int):
        super().__init__(f"{func} -> {code} ({_XR_ERRORS.get(code, 'XR error')})")
        self.code = code


class RuntimeLost(RuntimeError):
    """The runtime reported instance / session loss, or a call into it failed."""


class _XrFuncs:
    """Extension functions resolved through xrGetInstanceProcAddr from isaacteleop.oxr handles."""

    def __init__(self, handles):
        self.instance, self.session, self.space = handles.instance, handles.session, handles.space
        self._gipa = PFN_xrGetInstanceProcAddr(handles.proc_addr)
        self._fns = {}
        for name, argtypes in _SIGNATURES.items():
            fn = PFN_xrVoidFunction()
            res = self._gipa(self.instance, name.encode(), C.byref(fn))
            if res != 0 or not fn:
                raise XrError(f"xrGetInstanceProcAddr({name})", res)
            self._fns[name] = C.CFUNCTYPE(XrResult, *argtypes)(C.cast(fn, C.c_void_p).value)
        self._event = (C.c_uint8 * 4016)()

    def call(self, name: str, *args) -> int:
        res = self._fns[name](*args)
        if res < 0:
            raise XrError(name, res)
        return res

    def now(self) -> int:
        """XrTime for CLOCK_MONOTONIC now."""
        ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        out = XrTime()
        self.call("xrConvertTimespecTimeToTimeKHR", self.instance, C.byref(Timespec(ns // 10**9, ns % 10**9)),
                  C.byref(out))  # fmt: skip
        return out.value

    def poll_events(self) -> None:
        """Drain pending events; raises RuntimeLost on instance loss or a lost / exiting session."""
        while True:
            C.memset(self._event, 0, C.sizeof(self._event))
            C.cast(self._event, C.POINTER(C.c_int32))[0] = XR_TYPE_EVENT_DATA_BUFFER
            res = self.call("xrPollEvent", self.instance, C.cast(self._event, C.c_void_p))
            if res == XR_EVENT_UNAVAILABLE:
                return
            etype = C.cast(self._event, C.POINTER(C.c_int32))[0]
            if etype == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING:
                raise RuntimeLost("runtime reported instance loss pending")
            if etype == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED:
                state = C.cast(self._event, C.POINTER(XrEventDataSessionStateChanged)).contents.state
                if state in (XR_SESSION_STATE_LOSS_PENDING, XR_SESSION_STATE_EXITING):
                    raise RuntimeLost(f"session state {state} (loss pending / exiting)")


class _PushHand:
    """One push device carrying XR_EXT_hand_tracking data for one hand."""

    def __init__(self, xr: _XrFuncs, side: str):
        self.xr, self.side = xr, side
        self._info = XrPushDeviceHandTrackingInfoNV(
            XR_TYPE_PUSH_DEVICE_HAND_TRACKING_INFO_NV, None,
            XR_HAND_LEFT_EXT if side == "left" else XR_HAND_RIGHT_EXT, XR_HAND_JOINT_SET_DEFAULT_EXT,
        )  # fmt: skip
        ci = XrPushDeviceCreateInfoNV()
        ci.type = XR_TYPE_PUSH_DEVICE_CREATE_INFO_NV
        ci.next = C.cast(C.pointer(self._info), C.c_void_p)
        ci.baseSpace = xr.space  # isaacteleop.oxr's STAGE reference space
        ci.localizedName = f"EgoHand {side.capitalize()} Hand".encode()
        ci.serial = f"EGOHAND_{side.upper()}".encode()
        self.device = XrHandle()
        xr.call("xrCreatePushDeviceNV", xr.session, C.byref(ci), None, C.byref(self.device))
        self._joints = (XrHandJointLocationEXT * NUM_JOINTS)()
        self._view = np.frombuffer(self._joints, dtype=_JOINT_DTYPE)
        self._data = XrPushDeviceHandTrackingDataNV()
        self._data.type = XR_TYPE_PUSH_DEVICE_HAND_TRACKING_DATA_NV
        self._data.jointLocations = C.cast(self._joints, C.POINTER(XrHandJointLocationEXT))

    def push(self, positions, quats_xyzw, radii) -> None:
        v = self._view
        v["flags"] = XR_ALL_LOCATION_FLAGS
        v["quat"] = quats_xyzw
        v["pos"] = positions
        v["radius"] = radii
        self._data.timestamp = self.xr.now()
        self._data.jointCount = NUM_JOINTS
        self.xr.call("xrPushDevicePushHandTrackingNV", self.device, C.byref(self._data))

    def deactivate(self) -> None:
        """jointCount = 0 marks the hand inactive (the runtime has no timeout of its own)."""
        self._data.timestamp = self.xr.now()
        self._data.jointCount = 0
        self.xr.call("xrPushDevicePushHandTrackingNV", self.device, C.byref(self._data))

    def destroy(self) -> None:
        if self.device.value:
            dev, self.device = self.device, XrHandle()
            self.xr.call("xrDestroyPushDeviceNV", dev)


class RuntimeLink:
    """OpenXR session + one push device per hand, against the runtime named by ``env_path``."""

    def __init__(self, env_path, sides, app_name: str = "egohand-live openxr-push"):
        self.env_path = Path(env_path).expanduser()
        self.sides, self.app_name = tuple(sides), app_name
        self.session = self.xr = None
        self.hands: dict[str, _PushHand] = {}
        self._warned_push_disabled = False

    @property
    def connected(self) -> bool:
        return self.session is not None

    def listening(self) -> tuple[bool, str]:
        """Cheap check, no OpenXR calls: env file present and the runtime's IPC socket accepting."""
        if not self.env_path.is_file():
            return False, f"{self.env_path} not found (runtime not started yet?)"
        try:
            env = read_runtime_env(self.env_path)
        except (OSError, ValueError) as e:
            return False, f"cannot read {self.env_path}: {e}"
        return runtime_listening(env, self.env_path)

    def connect(self) -> None:
        """Open a session and create the push devices; raises (and cleans up) on failure."""
        ok, why = self.listening()
        if not ok:
            raise ConnectionError(why)
        env = read_runtime_env(self.env_path)
        if not push_devices_enabled(env) and not self._warned_push_disabled:
            log.warning("%s has NV_CXR_ENABLE_PUSH_DEVICES=%s: this runtime rejects push devices. Start it "
                        "with configs/cloudxr/egohand-standalone.env (Isaac Lab: --cloudxr_env PATH)",
                        self.env_path, env.get("NV_CXR_ENABLE_PUSH_DEVICES"))  # fmt: skip
            self._warned_push_disabled = True
        os.environ.update(env)  # XR_RUNTIME_JSON, NV_CXR_RUNTIME_DIR, ... (read at xrCreateInstance)
        os.environ.setdefault("OXR_NO_PRINTING", "true")
        from isaacteleop import oxr

        with _native_output() as out:  # the loader / runtime client print to fds 1 and 2
            session = oxr.OpenXRSession(self.app_name, list(XR_EXTENSIONS))
        log.debug("OpenXR session output:\n%s", out.text)
        hands: dict[str, _PushHand] = {}
        try:
            xr = _XrFuncs(session.get_handles())
            for side in self.sides:
                hands[side] = _PushHand(xr, side)
        except BaseException:
            for h in hands.values():
                _quietly(h.destroy)
            _quietly(session.close)
            raise
        self.session, self.xr, self.hands = session, xr, hands

    def push(self, side, positions, quats, radii) -> None:
        try:
            self.hands[side].push(positions, quats, radii)
        except XrError as e:
            raise RuntimeLost(str(e)) from e

    def deactivate(self, side) -> None:
        try:
            self.hands[side].deactivate()
        except XrError as e:
            raise RuntimeLost(str(e)) from e

    def poll_events(self) -> None:
        try:
            self.xr.poll_events()
        except XrError as e:
            raise RuntimeLost(str(e)) from e

    def close(self, deactivate: bool = True) -> None:
        """Best effort: deactivate, destroy the devices, close the session. After a lost
        connection every call fails and the runtime client prints IPC errors: kept for -v."""
        with _native_output() as out:
            for h in self.hands.values():
                if deactivate:
                    _quietly(h.deactivate)
                _quietly(h.destroy)
            if self.session is not None:
                _quietly(self.session.close)
        if out.text:
            log.debug("OpenXR teardown output:\n%s", out.text)
        self.session, self.xr, self.hands = None, None, {}


class _native_output(contextlib.AbstractContextManager):
    """Collect what native code writes to fds 1 and 2 (shown with -v, or on failure)."""

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.text = ""
        self._tmp = tempfile.TemporaryFile()
        self._saved = (os.dup(1), os.dup(2))
        os.dup2(self._tmp.fileno(), 1)
        os.dup2(self._tmp.fileno(), 2)
        return self

    def __exit__(self, exc_type, exc, tb):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self._saved[0], 1)
        os.dup2(self._saved[1], 2)
        for fd in self._saved:
            os.close(fd)
        self._tmp.seek(0)
        self.text = self._tmp.read().decode(errors="replace").strip()
        self._tmp.close()
        if exc is not None and self.text:
            log.debug("native output before the failure:\n%s", self.text)
        return False


def _quietly(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        log.debug("cleanup: %s", e)


# ---------------------------------------------------------------------------------------
# Hands stream
# ---------------------------------------------------------------------------------------


class HandStream:
    """ZMQ SUB on egohand-live's ``hands`` topic; ``poll`` returns the newest raw message.

    ZMQ heartbeats detect a dead TCP peer (e.g. the tracking host vanished) and reconnect.
    """

    def __init__(self, endpoint: str):
        import zmq

        from .protocol import TOPIC_HANDS, bind_or_connect

        self.zmq, self.endpoint = zmq, endpoint
        self.sock = zmq.Context.instance().socket(zmq.SUB)
        self.sock.setsockopt(zmq.RCVHWM, 8)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.RECONNECT_IVL, 250)
        self.sock.setsockopt(zmq.RECONNECT_IVL_MAX, 2000)
        self.sock.setsockopt(zmq.HEARTBEAT_IVL, 1000)
        self.sock.setsockopt(zmq.HEARTBEAT_TIMEOUT, 3000)
        self.sock.setsockopt(zmq.SUBSCRIBE, TOPIC_HANDS)
        self.mode = bind_or_connect(self.sock, endpoint)

    def poll(self, timeout_ms: int) -> bytes | None:
        if not self.sock.poll(timeout_ms):
            return None
        newest = None
        while True:
            try:
                parts = self.sock.recv_multipart(flags=self.zmq.NOBLOCK)
            except self.zmq.Again:
                return newest
            if len(parts) >= 2:
                newest = parts[1]

    def close(self) -> None:
        self.sock.close(linger=0)


def _decode(buf: bytes) -> dict | None:
    import msgpack

    msg = msgpack.unpackb(buf, raw=False)
    if msg.get("schema") != "egohand-live/hands/v1":
        return None
    return msg


def _f32(b, shape):
    return np.frombuffer(b, dtype="<f4").reshape(shape)


# ---------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------


def run(args) -> None:
    sides = ("left", "right") if args.hands == "both" else (args.hands,)
    placement = Placement(offset=args.offset, yaw_deg=args.yaw, scale=args.motion_scale, centre=args.scale_centre,
                          hand_height=tuple(getattr(args, "hand_height", (0.0, 0.0))))
    T_override = np.loadtxt(args.extrinsics).reshape(4, 4) if args.extrinsics else None
    stream = HandStream(args.connect)
    link = RuntimeLink(args.runtime_env, sides)
    log.info("hands from %s (%s), pushing %s; placement: STAGE offset %s, yaw %.1f deg, motion scale %.2f about "
             "desk %s, hand height left %+.3f right %+.3f m; runtime env %s", args.connect, stream.mode,
             "+".join(sides), placement.offset, placement.yaw_deg, placement.scale, placement.centre,
             *placement.hand_height, link.env_path)  # fmt: skip

    stop = []

    def on_signal(sig, _frame):
        stop.append(sig)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_signal)
    parent = int(os.environ.get(_REEXEC_ENV, "0") or 0)

    backoff = Backoff(0.5, 5.0)
    staleness = HandStaleness(sides, args.stale_after)
    t_start = time.monotonic()
    last_msg_t = None
    stream_warned = False
    waiting_logged_at = -1e9
    runtime_up, next_probe = False, 0.0
    last_status, last_parent_check = t_start, t_start
    n_msgs = 0
    n_push = {s: 0 for s in sides}
    push_ms, ages_ms = [], []
    warned_no_T = False

    def drop_link(reason: str, now: float) -> None:
        log.warning("runtime connection lost (%s); reconnecting", reason)
        link.close(deactivate=False)
        staleness.reset()
        backoff.failed(now)

    try:
        while not stop:
            now = time.monotonic()
            if not link.connected:
                if now >= next_probe:  # cheap liveness probe, 4 Hz: connect as soon as a runtime appears
                    next_probe = now + 0.25
                    up, why = link.listening()
                    if up and not runtime_up:
                        backoff.reset()
                    runtime_up = up
                    if not up and now - waiting_logged_at > 30.0:
                        log.info("waiting for the CloudXR runtime: %s", why)
                        waiting_logged_at = now
                if runtime_up and backoff.ready(now):
                    try:
                        link.connect()
                    except Exception as e:  # noqa: BLE001  (runtime still starting, push devices disabled, ...)
                        log.info("connecting to the CloudXR runtime failed (%s); retrying in %.1f s",
                                 e, backoff.failed(now))  # fmt: skip
                    else:
                        backoff.reset()
                        staleness.reset()
                        waiting_logged_at = -1e9
                        log.info("connected to the CloudXR runtime: push devices %s",
                                 ", ".join(f"{s}=0x{h.device.value:x}" for s, h in link.hands.items()))  # fmt: skip

            timeout_ms = 20 if link.connected else 50
            buf = stream.poll(timeout_ms)
            now = time.monotonic()
            if buf is not None:
                msg = _decode(buf)
                if msg is not None:
                    n_msgs += 1
                    last_msg_t = now
                    if stream_warned:
                        log.info("hands stream is back")
                        stream_warned = False
                    T = T_override if T_override is not None else msg.get("T_world_camera")
                    if T is None:
                        if not warned_no_T:
                            log.error("messages carry no T_world_camera: pass --extrinsics T_world_camera.txt "
                                      "(egohand-live run --extrinsics, or a calibrate-desk-* result)")  # fmt: skip
                            warned_no_T = True
                    elif link.connected:
                        T = np.asarray(T if T_override is not None else _f32(T, (4, 4)), np.float64)
                        try:
                            for h in msg["hands"]:
                                side = h["side"]
                                if side not in staleness.active:
                                    continue
                                t0 = time.perf_counter()
                                p, q = hand_to_stage(_f32(h["openxr26_positions"], (26, 3)),
                                                     _f32(h["openxr26_orientations"], (26, 4)), T, placement, side)  # fmt: skip
                                if not (np.isfinite(p).all() and np.isfinite(q).all()):
                                    continue
                                link.push(side, p, q, _f32(h["openxr26_radii"], (26,)))
                                push_ms.append((time.perf_counter() - t0) * 1e3)
                                staleness.pushed(side, now)
                                n_push[side] += 1
                            ages_ms.append((time.time() - float(msg.get("t_capture", time.time()))) * 1e3)
                        except RuntimeLost as e:
                            drop_link(str(e), now)

            if link.connected:
                try:
                    for side in staleness.expired(now):
                        link.deactivate(side)
                        staleness.deactivated(side)
                        log.info("%s hand: no fresh data for %.2f s -> inactive", side, args.stale_after)
                    link.poll_events()
                except RuntimeLost as e:
                    drop_link(str(e), now)

            silent = now - (last_msg_t if last_msg_t is not None else t_start)
            if not stream_warned and silent > args.stream_timeout:
                log.warning("no hands messages from %s for %.1f s (publisher stopped or unreachable?)",
                            args.connect, silent)  # fmt: skip
                stream_warned = True

            if parent and now - last_parent_check > 1.0:
                last_parent_check = now
                try:
                    os.kill(parent, 0)
                except ProcessLookupError:
                    log.warning("launcher process %d is gone; stopping", parent)
                    break

            if args.status_every > 0 and now - last_status >= args.status_every:
                dt = now - last_status
                pm = f"{np.mean(push_ms):.2f}" if push_ms else "-"
                age = f"{np.median(ages_ms):.0f} ms" if ages_ms else "-"
                state = "connected" if link.connected else "waiting for runtime"
                log.info("%s | msgs %.1f/s | pushes %s | active %s | transform+push %s ms | capture->push %s",
                         state, n_msgs / dt, {s: round(n / dt, 1) for s, n in n_push.items()},
                         {s: a for s, a in staleness.active.items()}, pm, age)  # fmt: skip
                last_status, n_msgs = now, 0
                n_push = {s: 0 for s in sides}
                push_ms, ages_ms = [], []
    finally:
        if link.connected:
            link.close(deactivate=True)
            log.info("hands deactivated, push devices destroyed, session closed")
        stream.close()
        if stop:
            log.info("stopped (signal %d)", stop[0])
