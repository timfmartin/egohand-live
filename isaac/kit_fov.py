"""Kit startup script: widen the viewport camera's field of view, e.g. for first-person teleoperation.

Isaac Lab's Kit viewer ignores ``VisualizerCfg.focal_length`` and keeps Kit's default lens
(about 60 degrees horizontal). Run this script inside Kit to set the viewport camera's focal length
from a horizontal field of view instead:

    ./isaaclab.sh -p scripts/environments/teleoperation/teleop_se3_agent.py ... \\
        --kit_args "--exec /path/to/egohand-live/isaac/kit_fov.py"

Environment variables:
    EGOHAND_HFOV        horizontal field of view in degrees (default 100, about a Vision Pro's)
    EGOHAND_FOV_CAMERA  camera prim to change (default /OmniverseKit_Persp, the viewport camera)

The script re-applies the lens on every app update, so it survives stage reloads and environment
resets; setting an unchanged value is skipped.
"""

import math
import os

import omni.kit.app
import omni.usd
from pxr import Usd, UsdGeom

HFOV = float(os.environ.get("EGOHAND_HFOV", "100"))
CAMERA = os.environ.get("EGOHAND_FOV_CAMERA", "/OmniverseKit_Persp")
_state = {"applied": 0}


def _apply(*_args):
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        return
    prim = stage.GetPrimAtPath(CAMERA)
    if not prim or not prim.IsValid():
        return
    cam = UsdGeom.Camera(prim)
    aperture = cam.GetHorizontalApertureAttr().Get() or 20.955
    focal = aperture / 2.0 / math.tan(math.radians(HFOV) / 2.0)
    attr = cam.GetFocalLengthAttr()
    current = attr.Get()
    if current is not None and abs(current - focal) < 1e-3:
        return
    # Kit keeps the viewport cameras in the session layer, whose opinions beat the root layer (the
    # default edit target): write there, or the change is silently overridden
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        attr.Set(focal)
    _state["applied"] += 1
    if _state["applied"] <= 3:
        now = attr.Get()
        if now is not None and abs(now - focal) < 1e-3:
            print(f"[egohand] {CAMERA}: focal length {focal:.2f} mm, horizontal FOV {HFOV:.0f} deg", flush=True)
        else:
            print(f"[egohand] {CAMERA}: focal length did not stick ({now} instead of {focal:.2f} mm)", flush=True)


try:  # Kit 107+: global event dispatcher
    import carb.eventdispatcher

    _sub = carb.eventdispatcher.get_eventdispatcher().observe_event(
        event_name=omni.kit.app.GLOBAL_EVENT_UPDATE, on_event=_apply, observer_name="egohand.kit_fov"
    )
except (ImportError, AttributeError):  # older Kit: update event stream
    _sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(_apply, name="egohand.kit_fov")

# --exec runs this file in a throwaway namespace: keep the subscription alive on a module that stays loaded
omni.kit.app._egohand_kit_fov_sub = _sub
print(f"[egohand] kit_fov: keeping {CAMERA} at {HFOV:.0f} deg horizontal FOV", flush=True)
