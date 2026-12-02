# Isaac Teleop / Isaac Lab hand tracking without a headset

`egohand-live openxr-push` feeds the tracked hands into NVIDIA's CloudXR OpenXR runtime as
**OpenXR push devices**. To Isaac Teleop, and so to Isaac Lab's teleoperation scripts, they look
like a headset's hand tracking: hand-driven Isaac Lab tasks run from the camera, with no headset,
no XR client and no changes to Isaac Lab.

```
egohand-live run --publish ──hands──► egohand-live openxr-push ──push devices──► CloudXR runtime
   (camera, GPU machine)               (camera -> desk -> OpenXR STAGE)                 │
                                                                                         ▼ HandTracker
                         Isaac Lab teleop_se3_agent.py / record_demos.py (standalone, no --xr)
                         HandsSource -> wrist (Se3AbsRetargeter) + fingers (DexHandRetargeter) -> robot
```

How it works:

- The runtime runs **standalone**: an emulated Quest 3 profile gives it an OpenXR system with no
  client attached, and `NV_CXR_ENABLE_PUSH_DEVICES=1` lets another process create devices
  ([configs/cloudxr/egohand-standalone.env](../configs/cloudxr/egohand-standalone.env): Isaac Lab's
  standalone profile with push devices on).
- `openxr-push` opens its own headless OpenXR session through `isaacteleop.oxr`, as Isaac Teleop
  plugins do, creates one `XR_NVX1_device_interface_base` push device per hand, and pushes the 26
  `XR_EXT_hand_tracking` joints of each hands message as it arrives. Isaac Teleop's `HandTracker`
  reads them unchanged: bit-exact, about 9 ms from push to read, and no controllers appear.
- Hands go from the camera frame to the OpenXR STAGE space through the desk frame
  (`T_world_camera`). The transform is rigid, so the OpenXR joint convention is kept (+Y out of the
  back of the hand, −Z toward the fingertips).

## Requirements

- Isaac Sim 6 at `~/isaacsim` (or set `ISAACSIM_PATH`), with Isaac Lab 3 and its teleop extra
  (`isaaclab_teleop`). Isaac Sim bundles the `isaacteleop` wheel, which contains the CloudXR
  runtime and the OpenXR loader. `openxr-push` needs `isaacteleop`. If you start it from
  egohand-live's own environment, it re-runs itself under `$ISAACSIM_PATH/python.sh` with this repo
  and `third_party/isaac_pydeps` on `PYTHONPATH`. Run `bash scripts/setup_isaac.sh` once to put
  pyzmq and msgpack there.
- **You must accept the NVIDIA CloudXR EULA.** The runtime is NVIDIA's proprietary software. Isaac
  Lab starts it and asks you to accept the EULA once per install directory. Set
  `ISAACLAB_CXR_ACCEPT_EULA=1` to accept it without the prompt. egohand-live ships no CloudXR files.
- A `T_world_camera` for the camera (`egohand-live calibrate-desk*`, see
  [tracking.md](tracking.md)). Synthetic hands carry their own.

## Run

Use three terminals, in any order: `openxr-push` waits for the runtime and reconnects when it
restarts. It is best to start the hands (1, 2) before Isaac Lab (3), so that the robot gets hands on
its first step (see [Behaviour and limits](#behaviour-and-limits)).

```bash
# 1. hands from the camera ...
egohand-live run --source realsense --extrinsics outputs/T_world_d405.txt --depth-scale 1.113 \
    --checkpoint checkpoints/egohand_slim.ckpt --compile --publish
#    ... or synthetic hands, to test without a camera
egohand-live synthetic --publish "tcp://*:5555"

# 2. hands -> CloudXR push devices (from egohand-live's venv; re-runs under Isaac Sim's Python)
egohand-live openxr-push --connect tcp://localhost:5555

# 3. Isaac Lab, standalone (no --xr) with the push-device profile; the runtime starts automatically
cd ~/IsaacLab
ISAACLAB_CXR_ACCEPT_EULA=1 ./isaaclab.sh -p scripts/environments/teleoperation/teleop_se3_agent.py \
    --task IsaacContrib-PickPlace-GR1T2-Abs --viz kit \
    --cloudxr_env /path/to/egohand-live/configs/cloudxr/egohand-standalone.env \
    env.sim.render_interval=6
```

Without `--xr`, the teleop script starts teleoperation on its own (`request_start()`). In the
viewport, **B** starts or resumes, **P** pauses (the robot holds its pose) and **R** resets. The
same arguments work for `scripts/tools/record_demos.py` (add `--dataset_file`, `--num_demos`) to
record demonstrations. `env.sim.render_interval=6` is an optional Hydra override that renders once
per environment step instead of three times; see [Performance](#performance).

Isaac Lab starts the runtime in `~/.cloudxr` and stops it on exit. That folder holds the runtime
library, the logs, TLS certificates for the headset proxy, the EULA marker and `run/cloudxr.env`.
`openxr-push` reads `~/.cloudxr/run/cloudxr.env` to find the runtime. To use a runtime you started
yourself, pass its env file with `--runtime-env`. Then start Isaac Lab with
`--no-auto_launch_cloudxr`, after sourcing the same file.

## First-person view

The task's viewer camera looks at the scene from far away. Teleoperation is much easier from the
robot's head, like the view in a headset. Two Hydra overrides put the viewer camera at the
position of the task's robot head camera (12 cm in front of the head, 1.68 m up), looking down at
the table. `isaac/kit_fov.py` widens the lens from Kit's default of about 60° to 100° horizontal,
which takes in the wheel, the basket and both hands. Isaac Lab's Kit viewer ignores
`VisualizerCfg.focal_length`, so the script sets the viewport camera's lens directly.

```bash
EGOHAND_HFOV=100 ISAACLAB_CXR_ACCEPT_EULA=1 ./isaaclab.sh -p scripts/environments/teleoperation/teleop_se3_agent.py \
    --task IsaacContrib-PickPlace-GR1T2-Abs --viz kit \
    --cloudxr_env /path/to/egohand-live/configs/cloudxr/egohand-standalone.env \
    --kit_args "--exec /path/to/egohand-live/isaac/kit_fov.py" \
    env.sim.render_interval=6 \
    'env.sim.default_visualizer_cfg.eye=[0.0,0.12,1.68]' 'env.sim.default_visualizer_cfg.lookat=[0.0,0.5,0.95]'
```

The G1 task (`IsaacContrib-PickPlace-G1-InspireFTP-Abs`) sets no visualizer camera, so the
`env.sim.default_visualizer_cfg.*` overrides fail there with `'NoneType' object has no attribute
'eye'`. Use the older viewer fields instead, which Isaac Lab forwards, with the eye lower for the
smaller robot: `'env.viewer.eye=[0.0,0.12,1.50]' 'env.viewer.lookat=[0.0,0.5,0.95]'`.

To move the camera while the task runs, use the **IsaacLab** panel → **Viewer Settings** →
**Camera Eye / Camera Target** (x right, y forward, z up, in metres). Moving the eye back past
y ≈ 0 puts it inside the robot's head.

## Placement

Where your desk lands in the OpenXR STAGE space (x right, y up, z toward you) decides where the
robot's hands go. Isaac Lab maps STAGE to the sim world through the task's XR anchor
(`XrCfg.anchor_pos/anchor_rot`). The pick-place tasks use the identity anchor, so world = (x, −z, y)
of STAGE. This lines the desk frame (x right, y away from you, z up) up with the world frame:

    world = desk + (offset_x, -offset_z, offset_y)          (identity anchor, no yaw)
          = desk + (0, 0.10, 1.00)                           (defaults)

| Option | Default | Meaning |
| --- | --- | --- |
| `--offset X,Y,Z` | `0,1,-0.1` | STAGE position of the desk origin (m); write `--offset=X,Y,Z` for negative values |
| `--yaw DEG` | 0 | turn the desk about the vertical, counter-clockwise seen from above |
| `--hand-height L,R` | `0,0` | per-hand height correction (m) when the tracker sees one hand higher than the other; write `--hand-height=L,R` for negative values |
| `--motion-scale S` | 1 | scale wrist motion about `--scale-centre`; hands keep their real size and shape |
| `--scale-centre X,Y,Z` | `0,0.3,0.1` | desk point (m) the scale is about |
| `--extrinsics FILE` | – | `T_world_camera` file, overrides the one in the messages |
| `--hands` | `both` | push `left`, `right` or `both` |
| `--stale-after S` | 0.25 | mark a hand inactive after this long without fresh data |
| `--stream-timeout S` | 2 | warn when no messages arrive for this long |
| `--runtime-env FILE` | `~/.cloudxr/run/cloudxr.env` | env file of the running runtime |

The defaults were tuned on `IsaacContrib-PickPlace-GR1T2-Abs`. Its anchor is the identity, the
table top is at about 1.0 m, the robot's idle wrists are at y = 0.25 m, and the steering wheel and
the basket are at y ≈ 0.45–0.5 m. With the defaults:

- the desk surface lands on the table top;
- the usual hand area (desk y 0.2–0.4 m, 5–15 cm above the desk) maps to wrist targets at world
  y 0.3–0.5 m, z 1.05–1.15 m, between the robot and the objects;
- left/right is unchanged: the wheel (x = −0.45 m) and the basket (x ≈ +0.6 m) are 45–60 cm to the
  side.

With synthetic hands, the robot tracked targets across this area and up to y = 0.5 m and
z = 1.2 m. If your camera sees only a narrow strip of the desk, `--motion-scale 1.5` reaches the wheel
and the basket with smaller hand motions. To tune further, add `--enable_debug_visualization` to the
teleop script to see hand joint markers, then:

- raise the `--offset` Y value when the robot's hands press into the table, and lower it when they
  float above;
- make Z more negative to move the work area away from the robot.

### Desk on the table

So that a hand resting on your desk puts the robot's palm on the sim table, set the `--offset`
Y value to

    offset_y = table_top + palm_to_wrist - wrist_height

- `table_top`: the packing table's top is at 0.994 m.
- `palm_to_wrist`: how far the frame the retargeter drives sits above the robot's palm when the
  palm lies flat. For the G1 Inspire hands (`*_wrist_yaw_link`) this is 2.4 cm.
- `wrist_height`: your tracked wrist joint's height above the desk with your hand flat on it,
  about 2.5 cm.

This needs an accurate desk plane. Calibrate with a board (`calibrate-desk-board`): on a plain
white desk the D405's depth finds too little texture for `calibrate-desk`. If your two flat hands
still read different heights, even them out with `--hand-height`; monocular depth can be off by a
few centimetres per hand. On the G1, with a D405 66 cm over the desk,
`--offset=0,0.994,-0.135 --hand-height=-0.007,0.029` put both palms on the table. The
`--hand-height` values belong to that camera and operator, so measure your own.

## Which tasks work

Tasks whose Isaac Teleop pipeline reads **hands** (`HandsSource`) work:

| Task | Pipeline | Status |
| --- | --- | --- |
| `IsaacContrib-PickPlace-GR1T2-Abs` | both wrists (Se3AbsRetargeter) + Fourier hands (DexHandRetargeter) | tested end to end with synthetic hands, and live with a D405 on one RTX 3080 Ti laptop |
| `IsaacContrib-PickPlace-G1-InspireFTP-Abs` | both wrists + Inspire hands (same pipeline shape) | runs live with a D405, both hands drive the robot; desk and table lined up (see [Desk on the table](#desk-on-the-table)) |

Tasks driven by **controllers** do not work. These use `ControllersSource` for trigger or squeeze
grippers, thumbstick locomotion or controller-pose IK, for example the Franka stack/lift teleop
pipelines and the locomanipulation tasks. Push devices carry hand tracking only, and the runtime does
not derive controllers from pushed hands. To drive a parallel-gripper arm from the camera, use
`isaac/arm_teleop.py` ([isaac_sim.md](isaac_sim.md#gripper-teleoperation-and-demonstrations)).

## Behaviour and limits

- **Staleness.** The CloudXR runtime has no timeout: it keeps a hand "tracked" at its last pose
  forever. So `openxr-push` marks a hand inactive (`jointCount = 0`) once it has had no fresh data
  for `--stale-after`. It also warns when the stream is silent for `--stream-timeout`. If
  `openxr-push` is killed, the runtime drops its devices. If it is frozen (e.g. `SIGSTOP`), the hands
  freeze with it.
- **What the robot does without hands.** This is Isaac Teleop's behaviour, the same as with a
  headset:
  - While a hand is inactive, its wrist target holds the last pose and the dex-hand retargeter
    opens the fingers, which drops a held object. Raise `--stale-after` (e.g. 1.0) to ride through
    short tracking dropouts, at the cost of holding a stale pose longer.
  - Before the first hand pose, and after an environment reset, the wrist target is the world
    origin. Keep your hands in view when Isaac Lab starts, or press **P** until they are tracked
    and then **B**.
- **Timing.** Each message is pushed on arrival and stamped with the arrival time. The runtime gives
  readers the newest sample as is, with no prediction, so the added latency is a few ms.
- **Reconnects.** When the runtime is not up yet, stops, restarts or reports instance or session
  loss, `openxr-push` closes its session and retries. It checks the runtime's socket 4 times a second
  and retries failed connects with backoff (0.5 s, doubling to 5 s). After reconnecting it creates
  new push devices. SIGINT and SIGTERM deactivate both hands and destroy the devices.
- **One pusher per runtime.** Run a single `openxr-push` per runtime: a second one creates a second
  pair of hands.
- **Head pose.** The emulated profile has a fixed head at STAGE (0, 1.6, 0). Tasks that use the
  head pose see a head that never moves.
- **Monocular depth.** The camera hands carry the tracker's depth error. Wrist-pose tasks are more
  sensitive to it than finger retargeting, which works in the wrist frame, so measure
  `--depth-scale` (see [tracking.md](tracking.md)).
- **Ports.** Isaac Lab's auto-launch also starts the runtime's WSS proxy for headset clients (TLS,
  port 48322). Nothing connects to it in this mode.

## Performance

On an RTX 3080 Ti laptop, the stock GR1T2 pick-place task stepped at 3.7–4.4 environment steps per
second, about 0.2× real time. With `env.sim.render_interval=6` it stepped at 5.8, about 0.3× real
time. Because the sim runs slower than the hands, the robot lags fast hand motion. With the
synthetic hands at normal speed, the wrists followed their targets within 3–6 mm (median). With
their motion scaled 1.6×, the median error grew to 7–8 cm. The cost comes from the task (Pink IK, 6
physics substeps per step, rendering), not from `openxr-push`, which spends about 0.5 ms per
message.
