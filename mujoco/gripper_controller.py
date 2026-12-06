"""Standalone gripper controller (independent of ArmController).

The simulation is kinematic (no mj_step), so grasping is emulated:
  * fingers stop when they touch a free body named ``object_*``
  * a grasped object is carried rigidly with the gripper
  * on release the object falls to the ground
"""

import mujoco
import numpy as np

GRIPPER_JOINT_NAMES = ["finger_left_joint", "finger_right_joint"]

# gap between finger inner faces when closed (m)
GRIPPER_CLOSED_GAP = 0.016

# fraction of full stroke per second
GRIPPER_SPEED = 2.0

# grasp zone in gripper_base frame (fingers point along -y)
GRASP_Y = (-0.135, -0.010)
GRASP_X_MAX = 0.025
GRASP_Z_MAX = 0.025

GRAVITY = 9.81


class GripperController:

    def __init__(self, model, data):

        self.model = model
        self.data = data

        self.qpos_adr = []
        self.ranges = []

        for name in GRIPPER_JOINT_NAMES:
            jid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, name
            )
            if jid < 0:
                raise RuntimeError(f"Gripper joint '{name}' not found.")
            self.qpos_adr.append(int(model.jnt_qposadr[jid]))
            self.ranges.append(model.jnt_range[jid].copy())

        self.base_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "gripper_base"
        )

        # ---- graspable objects (free bodies named object_*) ----
        self.objects = {}

        for b in range(model.nbody):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
            if not name or not name.startswith("object_"):
                continue
            if model.body_jntnum[b] != 1:
                continue
            j = model.body_jntadr[b]
            if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            geom = model.body_geomadr[b]
            self.objects[name] = {
                "body": b,
                "adr": int(model.jnt_qposadr[j]),
                "half": model.geom_size[geom].copy(),  # box half sizes
            }

        self.held = None          # name of held object
        self.held_rel = None      # (pos, R) of object in gripper frame
        self.held_width = 0.0
        self.falling = {}         # name -> vertical velocity

        # 0.0 = fully closed, 1.0 = fully open
        self.opening = 1.0
        self.target = 1.0
        self._apply()

    # ----------------------------------------------------
    # internals
    # ----------------------------------------------------

    def _apply(self):
        for adr, (low, high) in zip(self.qpos_adr, self.ranges):
            self.data.qpos[adr] = low + self.opening * (high - low)
        mujoco.mj_forward(self.model, self.data)

    def _base_pose(self):
        return (
            self.data.xpos[self.base_id].copy(),
            self.data.xmat[self.base_id].reshape(3, 3).copy(),
        )

    def _object_pose(self, name):
        adr = self.objects[name]["adr"]
        pos = self.data.qpos[adr:adr + 3].copy()
        quat = self.data.qpos[adr + 3:adr + 7].copy()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        return pos, R.reshape(3, 3)

    def _set_object_pose(self, name, pos, R):
        adr = self.objects[name]["adr"]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.flatten())
        self.data.qpos[adr:adr + 3] = pos
        self.data.qpos[adr + 3:adr + 7] = quat

    def _width_along_x(self, name, rel_R):
        """Object extent along the finger-closing axis (gripper x)."""
        half = self.objects[name]["half"]
        return 2.0 * float(np.sum(np.abs(rel_R[0, :]) * half))

    def _opening_for_width(self, width):
        stroke = self.ranges[0][1] - self.ranges[0][0]
        q = (width - GRIPPER_CLOSED_GAP) / 2.0
        return float(np.clip(q / stroke, 0.0, 1.0))

    def _find_graspable(self):
        """Object between the fingers that is narrower than the opening."""
        bpos, bR = self._base_pose()

        for name in self.objects:
            if name in self.falling:
                continue
            pos, R = self._object_pose(name)
            rel_p = bR.T @ (pos - bpos)
            rel_R = bR.T @ R
            if not (GRASP_Y[0] <= rel_p[1] <= GRASP_Y[1]):
                continue
            if abs(rel_p[0]) > GRASP_X_MAX or abs(rel_p[2]) > GRASP_Z_MAX:
                continue
            width = self._width_along_x(name, rel_R)
            return name, rel_p, rel_R, width
        return None

    def _carry(self):
        bpos, bR = self._base_pose()
        rel_p, rel_R = self.held_rel
        self._set_object_pose(self.held, bpos + bR @ rel_p, bR @ rel_R)

    def _drop(self, dt):
        for name in list(self.falling):
            half_z = self.objects[name]["half"][2]
            self.falling[name] += GRAVITY * dt
            adr = self.objects[name]["adr"]
            z = self.data.qpos[adr + 2] - self.falling[name] * dt
            if z <= half_z:
                z = half_z
                del self.falling[name]
                # land upright, keep yaw
                pos, R = self._object_pose(name)
                yaw = np.arctan2(R[1, 0], R[0, 0])
                c, s_ = np.cos(yaw), np.sin(yaw)
                R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
                self._set_object_pose(name, np.array([pos[0], pos[1], z]), R)
            else:
                self.data.qpos[adr + 2] = z

    # ----------------------------------------------------
    # public API
    # ----------------------------------------------------

    def set_opening(self, opening, immediate=False):
        self.target = float(np.clip(opening, 0.0, 1.0))
        if immediate:
            self.opening = self.target
            self._apply()

    def open(self):
        self.set_opening(1.0)

    def close(self):
        self.set_opening(0.0)

    def get_opening(self):
        return self.opening

    def get_width(self):
        """Gap between the finger inner faces in metres."""
        a = self.qpos_adr
        return GRIPPER_CLOSED_GAP + self.data.qpos[a[0]] + self.data.qpos[a[1]]

    def get_held_object(self):
        return self.held

    def reset_objects(self):
        """Put every object back where the XML placed it."""
        self.held = None
        self.falling.clear()
        for name, o in self.objects.items():
            adr = o["adr"]
            self.data.qpos[adr:adr + 7] = self.model.qpos0[adr:adr + 7]
        mujoco.mj_forward(self.model, self.data)

    def update(self, dt):

        # ---- finger motion ----
        error = self.target - self.opening
        min_open = (
            self._opening_for_width(self.held_width) if self.held else 0.0
        )

        if abs(error) > 1e-6:
            step = GRIPPER_SPEED * dt
            self.opening += float(np.clip(error, -step, step))

        # fingers cannot close past a held object
        if self.held and self.opening < min_open:
            self.opening = min_open

        # ---- grasp / release ----
        if self.held is None:
            if self.target < self.opening:           # closing
                mujoco.mj_forward(self.model, self.data)
                hit = self._find_graspable()
                if hit:
                    name, rel_p, rel_R, width = hit
                    if self.get_width() <= width + 0.002:
                        self.held = name
                        self.held_rel = (rel_p, rel_R)
                        self.held_width = width
                        self.opening = max(
                            self.opening, self._opening_for_width(width)
                        )
        else:
            if self.opening > min_open + 0.03:       # fingers opened
                self.falling[self.held] = 0.0
                self.held = None

        self._apply()

        if self.held:
            self._carry()

        self._drop(dt)
