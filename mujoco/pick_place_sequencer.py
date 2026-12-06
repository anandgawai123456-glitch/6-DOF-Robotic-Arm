"""Automatic pick & place using smooth (quintic) joint trajectories.

Every arm motion uses the same trajectory generator as HOME, so the
motion looks identical to "go home".
"""

import numpy as np
import mujoco

# Joint pose that puts the fingers around an object lying at the
# reference spot (0.0865, -1.306) – other spots are reached by
# rotating joint 1 only.
REF_XY = np.array([0.08653, -1.306])
PREGRASP = np.array([0.0, 1.00, 0.60, 0.0, 0.0, 0.0])   # above the object
GRASP = np.array([0.0, 1.60, 0.00, 0.0, 0.0, 0.0])      # fingers around it


def reach_angle(xy):
    """Joint-1 angle that swings the reference pose over (x, y)."""
    return float(
        np.arctan2(xy[1], xy[0]) - np.arctan2(REF_XY[1], REF_XY[0])
    )


def reach_radius_error(xy):
    return abs(float(np.linalg.norm(xy) - np.linalg.norm(REF_XY)))


class PickPlaceSequencer:

    def __init__(self, model, data, arm, gripper):

        self.model = model
        self.data = data
        self.arm = arm
        self.gripper = gripper

        self.steps = []
        self.current = None
        self.started = False
        self.message = "Idle"

        pad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "place_pad")
        self.pad_xy = model.geom_pos[pad][:2].copy() if pad >= 0 else None

    @property
    def active(self):
        return self.current is not None or bool(self.steps)

    # ---------------------------------------------------
    # building sequences
    # ---------------------------------------------------

    def _pose(self, base, angle):
        q = base.copy()
        q[0] = angle
        return q

    def _object_xy(self, name):
        adr = self.gripper.objects[name]["adr"]
        return self.data.qpos[adr:adr + 2].copy()

    def _pick_steps(self, angle):
        return [
            ("text", "Opening gripper"),
            ("gripper", 1.0),
            ("text", "Moving above object"),
            ("move", self._pose(PREGRASP, angle), 2.5),
            ("text", "Lowering"),
            ("move", self._pose(GRASP, angle), 2.0),
            ("text", "Grasping"),
            ("gripper", 0.0),
            ("text", "Lifting"),
            ("move", self._pose(PREGRASP, angle), 2.0),
        ]

    def _place_steps(self, angle):
        return [
            ("text", "Carrying to pad"),
            ("move", self._pose(PREGRASP, angle), 2.5),
            ("text", "Lowering"),
            ("move", self._pose(GRASP, angle), 2.0),
            ("text", "Releasing"),
            ("gripper", 1.0),
            ("text", "Retreating"),
            ("move", self._pose(PREGRASP, angle), 2.0),
        ]

    def _start(self, steps):
        self.arm.joint_trajectory.cancel()
        self.steps = steps
        self.current = None
        self.started = False

    def pick(self, name):
        xy = self._object_xy(name)
        if reach_radius_error(xy) > 0.04:
            self.message = "Object is out of reach"
            return False
        self._start(self._pick_steps(reach_angle(xy)) + [("text", "Picked")])
        return True

    def pick_and_place(self, name):
        xy = self._object_xy(name)
        if self.pad_xy is None or reach_radius_error(xy) > 0.04:
            self.message = "Object is out of reach"
            return False
        steps = self._pick_steps(reach_angle(xy))
        steps += self._place_steps(reach_angle(self.pad_xy))
        steps += [
            ("text", "Returning home"),
            ("move", self.arm.home.copy(), 3.0),
            ("text", "Done"),
        ]
        self._start(steps)
        return True

    def cancel(self):
        self.steps = []
        self.current = None
        self.arm.joint_trajectory.cancel()
        self.message = "Cancelled"

    # ---------------------------------------------------
    # run (call every tick BEFORE arm.update)
    # ---------------------------------------------------

    def update(self, dt):

        while True:

            if self.current is None:
                if not self.steps:
                    return
                self.current = self.steps.pop(0)
                self.started = False

            kind = self.current[0]

            if kind == "text":
                self.message = self.current[1]
                self.current = None
                continue

            if kind == "move":
                if not self.started:
                    self.arm.joint_trajectory.start(
                        self.data.qpos[:6].copy(),
                        self.current[1],
                        duration=self.current[2],
                    )
                    self.started = True
                    return
                if self.arm.joint_trajectory.active:
                    return
                self.current = None
                continue

            if kind == "gripper":
                if not self.started:
                    self.gripper.set_opening(self.current[1])
                    self.started = True
                    return
                done = abs(
                    self.gripper.get_opening() - self.current[1]
                ) < 0.01
                holding = (
                    self.current[1] == 0.0
                    and self.gripper.get_held_object() is not None
                )
                if done or holding:
                    self.current = None
                    continue
                return
