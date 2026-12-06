# 6-DOF Robotic Arm with Gripper

 video: https://drive.google.com/file/d/1zKJP4VXhTDVj2gjk4NMyp8ULqEbR9Nxk/view?usp=sharing

A 6-axis robotic arm built from custom STL meshes, with:

- a **MuJoCo** simulation (kinematic control, inverse kinematics, recorder/playback),
- a **PyQt5 control station** for the arm,
- a **gripper controller and panel** (separate code, shown inside the main GUI; two-finger parallel gripper with grasp-test objects and automatic pick & place),
- a **ROS 2** workspace (URDF description, launch files, controller node, joint monitor).

The MuJoCo side is the main, working part of the project. The ROS 2 side is the earlier / parallel setup.

---

## Quick start

```bash
cd ~/robotic_arm_ws
source .venv/bin/activate            # Python 3.12 venv with mujoco, PyQt5, numpy
python mujoco/arm_gui.py             # arm control station + gripper window + MuJoCo viewer
```

Starting the GUI opens two things: the control station (joints, Cartesian, gripper, pick & place and recorder in one scrollable window) and the MuJoCo 3D viewer.

Other entry points:

| Command | What it does |
|---|---|
| `python mujoco/arm_controller.py` | Keyboard control of the arm in a terminal |
| `python mujoco/pick_place_demo.py` | Scripted pick-and-place motion |
| `python mujoco/view_robotic_arm.py` | Just view the model |
| `python mujoco/inspect_model.py` | Print model info (bodies, joints, DOFs) |

Run scripts from the workspace root (`~/robotic_arm_ws`), since several use the relative path `mujoco/robotic_arm.xml`.

---

## Project layout

```
robotic_arm_ws/
├── mujoco/                     MuJoCo simulation (main project)
│   ├── robotic_arm.xml         Robot model: arm + gripper + test objects
│   ├── arm_gui.py              PyQt5 arm control station (+ launches gripper window)
│   ├── arm_controller.py       ArmController: joint/Cartesian control, IK, trajectories
│   ├── arm_trajectory.py       Quintic (smooth) joint trajectory generator
│   ├── arm_recorder.py         Motion recorder / playback (JSON)
│   ├── gripper_controller.py   GripperController: fingers, grasp emulation
│   ├── gripper_gui.py          Gripper panel (embedded in the main GUI)
│   ├── pick_place_sequencer.py Automatic pick & place with smooth trajectories
│   ├── ik_solver.py            Standalone damped-least-squares IK
│   ├── pick_place_demo.py      Scripted pick & place demo
│   ├── test_*.py, verify_*.py  FK / IK / Jacobian / per-joint tests
│   └── *_backup.py             Older versions kept for reference
├── src/                        ROS 2 packages (colcon workspace)
│   ├── robotic_arm_description/  URDF/xacro, STL meshes, launch files, controller config
│   ├── robotic_arm_controller/   arm_controller_node (ROS 2 node)
│   └── arm_diagnostics/          arm_monitor: prints /joint_states live
├── robot_motion.json           Example recorded motion
├── screenshot.png
└── .venv/                      Python virtual environment
```

---

## The robot

### Arm

Six revolute joints, all limited to ±π rad (joint 6 is a clean wrist roll: a fixed housing, a spinning flange with an orange marker, and the gripper on its axis):

| Joint | Axis (local) | Role |
|---|---|---|
| `joint_1` | Z | Base rotation |
| `joint_2` | Y | Shoulder |
| `joint_3` | Y | Elbow |
| `joint_4` | X | Forearm roll |
| `joint_5` | Y | Wrist pitch |
| `joint_6` | Y | Wrist roll about the gripper axis |

The meshes in `src/robotic_arm_description/meshes/` are shared by MuJoCo (scaled ×10 in the XML) and the URDF (scaled ×0.001).

### Gripper

A parallel two-finger gripper bolted to the end of the tool body (`tool0`), so it rotates with `joint_6`.

- Fingers point along the tool's **−Y** axis and close along its **X** axis.
- Joints: `finger_left_joint`, `finger_right_joint` (slide, 0 – 35 mm each).
- Gap between fingers: **16 mm closed → 86 mm open**.
- Site `gripper_tip` marks the fingertip centre (green dot).
- The model has 8 DOF total: `qpos[0:6]` arm, `qpos[6:8]` fingers, then 7 values per free object.

### Test objects

Three free-body blocks (names start with `object_`) and a green placement pad:

| Object | Size | Reach pose (`[j1..j6]`) |
|---|---|---|
| `object_block_a` (red) | 40×40×100 mm | `[0, 1.60, 0, 0, 0, 0]` |
| `object_block_b` (blue) | 40×40×100 mm | `[0.5, 1.60, 0, 0, 0, 0]` |
| `object_block_c` (yellow) | 60×60×100 mm | `[-0.5, 1.60, 0, 0, 0, 0]` |
| Place pad (green) | 140×140 mm | `[-1.0, 1.60, 0, 0, 0, 0]` |

Any body named `object_*` with a free joint and a box geom is automatically graspable.

---

## Arm control (`arm_gui.py` / `arm_controller.py`)

The simulation is **kinematic**: joint positions are written directly (no `mj_step`), so there is no dynamics or collision response.

**Control modes**

- **JOINT** – move individual joints (sliders in the GUI; `1`–`6` select, `+`/`-` step in the terminal controller).
- **WORLD** – move the TCP along world X/Y/Z using Jacobian-based damped-least-squares IK.
- **TOOL** – move the TCP along the tool's own axes.

**Other features**

- Home position with smooth quintic trajectory.
- STOP MOTION button.
- Live status: mode, TCP position, target, position error.
- Joint limits enforced every update.
- **Recorder**: record, stop, save/load JSON, play (0.25×–1.0× speed), pause, reset. See `robot_motion.json` for the format (`time`, `joints`, `tcp` per sample).

Terminal controller keys: `j`/`w`/`t` modes, `h` home, `x/y/z` and `X/Y/Z` Cartesian ±, `q` quit.

---

## Gripper control (`gripper_gui.py` / `gripper_controller.py`)

The gripper is intentionally independent of the arm controller. `arm_gui.py` only creates a `GripperController`, shows the `GripperGUI` window, and calls `gripper.update(dt)` each tick.

**Gripper panel** (inside the main window): OPEN, CLOSE, opening slider (0–100 %), live opening/width readout, "Holding: …" indicator, RESET OBJECTS.

**Python API**

```python
from gripper_controller import GripperController

g = GripperController(model, data)
g.open(); g.close()
g.set_opening(0.5)          # 0.0 closed … 1.0 open
g.update(dt)                # call every tick (fingers move smoothly)
g.get_width()               # finger gap in metres
g.get_held_object()         # e.g. "object_block_a" or None
g.reset_objects()           # return objects to their XML positions
```

**Grasp emulation** (because the simulation is kinematic):

1. While closing, the controller looks for an `object_*` body inside the grasp zone between the fingers.
2. When the finger gap reaches the object's width, the object is *grasped*: fingers stop on it and the object is carried rigidly with the gripper.
3. When the fingers open, the object is released and falls straight down to the ground (assumes it lands upright, keeping its yaw).

Limitations: boxes only, no friction/slip, no collisions with the arm or other objects, objects land on the ground plane (not on top of each other).

### Try a pick and place

**Automatic:** in the **PICK & PLACE** panel choose a block and press **PICK** or **PICK && PLACE ON PAD**. The arm opens the gripper, moves above the block, lowers, grasps, lifts, carries it to the green pad, releases and returns home, all with the same smooth quintic motion as HOME. Use **CANCEL SEQUENCE** or **STOP MOTION** to abort.

**Manual:** press OPEN, set the joint sliders to `[0, 1.60, 0, 0, 0, 0]` (joint 2 ≈ 91.7°), press CLOSE ("Holding: block_a"), lift with joint 2, rotate joint 1 to −57°, lower and press OPEN.

**Smooth Cartesian moves:** the +X/−X/+Y/−Y/+Z/−Z buttons and **GO TO XYZ** solve IK for the goal and then move with a quintic joint trajectory (the same generator as HOME). Step size is selectable (5–100 mm).

---

## ROS 2 workspace (`src/`)

```bash
cd ~/robotic_arm_ws
colcon build
source install/setup.bash
ros2 launch robotic_arm_description display.launch.py     # RViz + joint_state_publisher_gui
ros2 launch robotic_arm_description gazebo.launch.py      # Gazebo
ros2 launch robotic_arm_description controllers.launch.py # ros2_control controllers
ros2 run arm_diagnostics arm_monitor                      # live /joint_states
```

Notes:

- The URDF (`urdf/robotic_arm.urdf`) **does not include the gripper yet**.
- `config/controllers.yaml` uses joint names `joint_1…joint_6`, while the URDF uses `joint1…joint6` – these need to match for `ros2_control`.
- `display.launch.py` contains a hard-coded absolute path to the URDF.

---

## Known issues / notes

- The `tcp` site now sits at the gripper fingertips (it used to be near the world origin). Old recordings in `robot_motion.json` contain the old TCP values; their joint values still play back fine.
- Cartesian moves are position-only (no orientation constraint), so the tool orientation can drift.
- The recorder saves only the six arm joints – gripper actions are not recorded.
- The model now has more than 6 DOF, so standalone scripts that assign `data.qpos[:] = <6 values>` (`test_ik.py`, `test_fk.py`, `ik_motion_demo.py`, `ik_visualize.py`, `verify_jacobian.py`, …) need `qpos[:6]`. `ik_solver.py` is already updated.
- `robotic_arm_old_tool_backup.xml` is the model before the joint-6 rebuild.
- `robotic_arm_no_gripper_backup.xml` and `*_no_gripper_backup.py` are the pre-gripper versions.

## Requirements

- Python 3.12, `mujoco`, `numpy`, `PyQt5` (installed in `.venv`)
- ROS 2 (optional, only for `src/`)
