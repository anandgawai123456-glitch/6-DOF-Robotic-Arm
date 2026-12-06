import time
import sys
import select
import termios
import tty

import numpy as np
import mujoco
import mujoco.viewer

from arm_trajectory import QuinticTrajectory


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "mujoco/robotic_arm.xml"

DT = 0.02

XYZ_STEP = 0.005
JOINT_STEP = np.deg2rad(5.0)

DAMPING = 0.15
IK_STEP = 0.15
IK_ITERATIONS = 1

MAX_JOINT_STEP = np.deg2rad(0.5)
POSITION_TOLERANCE = 1e-4

JOINT_NAMES = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
]


# ============================================================
# KEYBOARD
# ============================================================

class Keyboard:

    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.fd)

    def start(self):
        tty.setcbreak(self.fd)

    def stop(self):
        termios.tcsetattr(
            self.fd,
            termios.TCSADRAIN,
            self.old_settings
        )

    def get_key(self):

        readable, _, _ = select.select(
            [sys.stdin],
            [],
            [],
            0
        )

        if readable:
            return sys.stdin.read(1)

        return None


# ============================================================
# ARM CONTROLLER
# ============================================================

class ArmController:

    def __init__(self, model, data):

        self.model = model
        self.data = data

        # ----------------------------------------------------
        # Validate robot model
        # ----------------------------------------------------

        if model.nq < 6 or model.nv < 6:
            raise RuntimeError(
                "Robot model must have at least six joint DOFs."
            )

        # ----------------------------------------------------
        # Find TCP site
        # ----------------------------------------------------

        self.tcp_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_SITE,
            "tcp"
        )

        if self.tcp_id < 0:
            raise RuntimeError(
                "TCP site 'tcp' was not found."
            )

        # ----------------------------------------------------
        # Mode and joint selection
        # ----------------------------------------------------

        self.mode = "WORLD"
        self.selected_joint = 0

        # ----------------------------------------------------
        # Home position
        # ----------------------------------------------------

        self.home = np.zeros(6)

        # ----------------------------------------------------
        # Trajectory generator
        # ----------------------------------------------------

        self.joint_trajectory = QuinticTrajectory()

        # ----------------------------------------------------
        # Initial forward kinematics
        # ----------------------------------------------------

        mujoco.mj_forward(
            self.model,
            self.data
        )

        # ----------------------------------------------------
        # Cartesian target
        # ----------------------------------------------------

        self.target_position = (
            self.data.site_xpos[self.tcp_id].copy()
        )

        self.last_target_position = (
            self.target_position.copy()
        )

    # ========================================================
    # RECORDED JOINT PLAYBACK
    # ========================================================

    def apply_recorded_joints(self, joint_positions):

        positions = np.asarray(
            joint_positions,
            dtype=float
        )

        if positions.shape != (6,):
            raise ValueError(
                "Expected six joint positions."
            )

        self.joint_trajectory.cancel()

        self.data.qpos[:6] = positions

        self.apply_joint_limits()

        mujoco.mj_forward(
            self.model,
            self.data
        )

        self.sync_target_to_tcp()

    # ========================================================
    # TCP POSITION
    # ========================================================

    def get_tcp_position(self):

        mujoco.mj_forward(
            self.model,
            self.data
        )

        return self.data.site_xpos[
            self.tcp_id
        ].copy()

    # ========================================================
    # TCP ROTATION
    # ========================================================

    def get_tcp_rotation(self):

        mujoco.mj_forward(
            self.model,
            self.data
        )

        return self.data.site_xmat[
            self.tcp_id
        ].reshape(3, 3).copy()

    # ========================================================
    # POSITION JACOBIAN
    # ========================================================

    def get_position_jacobian(self):

        jac_pos = np.zeros(
            (3, self.model.nv)
        )

        jac_rot = np.zeros(
            (3, self.model.nv)
        )

        mujoco.mj_jacSite(
            self.model,
            self.data,
            jac_pos,
            jac_rot,
            self.tcp_id
        )

        return jac_pos[:, :6]

    # ========================================================
    # JOINT LIMITS
    # ========================================================

    def apply_joint_limits(self):

        for i in range(6):

            low = self.model.jnt_range[i, 0]
            high = self.model.jnt_range[i, 1]

            self.data.qpos[i] = np.clip(
                self.data.qpos[i],
                low,
                high
            )

    def get_joint_limits(self):

        return self.model.jnt_range[:6].copy()

    # ========================================================
    # NUMERICAL INVERSE KINEMATICS
    # ========================================================

    def solve_ik(self, target):

        target = np.asarray(
            target,
            dtype=float
        )

        if target.shape != (3,):
            raise ValueError(
                "Cartesian target must contain three values."
            )

        for _ in range(IK_ITERATIONS):

            mujoco.mj_forward(
                self.model,
                self.data
            )

            current = (
                self.data.site_xpos[
                    self.tcp_id
                ].copy()
            )

            error = target - current

            error_norm = np.linalg.norm(error)

            if error_norm < POSITION_TOLERANCE:
                break

            J = self.get_position_jacobian()

            # Damped Least Squares:
            # dq = J.T @ inv(J @ J.T + lambda^2 I) @ error

            A = (
                J @ J.T
                +
                DAMPING**2 * np.eye(3)
            )

            try:

                dq = (
                    J.T
                    @ np.linalg.solve(A, error)
                )

            except np.linalg.LinAlgError:

                print("\nIK matrix solve failed.")
                break

            dq *= IK_STEP

            # Limit maximum movement per joint per update

            largest_step = np.max(
                np.abs(dq)
            )

            if largest_step > MAX_JOINT_STEP:

                dq *= (
                    MAX_JOINT_STEP / largest_step
                )

            self.data.qpos[:6] += dq

            self.apply_joint_limits()

            mujoco.mj_forward(
                self.model,
                self.data
            )

        return self.data.qpos[:6].copy()

    # ========================================================
    # SMOOTH CARTESIAN MOVE (IK goal + quintic joint trajectory)
    # ========================================================

    def solve_ik_goal(self, target, max_iterations=400, tolerance=5e-4):
        """Solve IK on a scratch copy; returns (q, error_m)."""

        target = np.asarray(target, dtype=float)

        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        q = scratch.qpos[:6].copy()

        low = self.model.jnt_range[:6, 0]
        high = self.model.jnt_range[:6, 1]

        error_norm = np.inf

        for _ in range(max_iterations):

            scratch.qpos[:6] = q
            mujoco.mj_forward(self.model, scratch)

            error = target - scratch.site_xpos[self.tcp_id]
            error_norm = np.linalg.norm(error)

            if error_norm < tolerance:
                break

            jac_pos = np.zeros((3, self.model.nv))
            jac_rot = np.zeros((3, self.model.nv))

            mujoco.mj_jacSite(
                self.model, scratch, jac_pos, jac_rot, self.tcp_id
            )

            J = jac_pos[:, :6]

            dq = J.T @ np.linalg.solve(
                J @ J.T + 0.02**2 * np.eye(3), error
            )

            q = np.clip(q + 0.5 * dq, low, high)

        return q, float(error_norm)

    def move_to_cartesian(self, target, duration=None):
        """Smoothly (quintic) move the TCP to a world XYZ target.

        Returns True if the target is reachable and motion started.
        """

        target = np.asarray(target, dtype=float)

        q_goal, error = self.solve_ik_goal(target)

        if error > 0.003:
            print(f"\nTarget not reachable (IK error {error*1000:.1f} mm)")
            return False

        distance = np.linalg.norm(target - self.get_tcp_position())

        if duration is None:
            duration = max(0.8, 0.8 + 3.0 * distance)

        self.joint_trajectory.start(
            self.data.qpos[:6].copy(), q_goal, duration=duration
        )

        return True

    # ========================================================
    # SMOOTH JOINT TARGET
    # ========================================================

    def set_joint_target(
        self,
        index,
        angle_rad,
        duration=2.0
    ):

        if not 0 <= index < 6:
            raise ValueError(
                "Joint index must be between 0 and 5."
            )

        start = self.data.qpos[:6].copy()
        target = start.copy()

        low = self.model.jnt_range[index, 0]
        high = self.model.jnt_range[index, 1]

        target[index] = np.clip(
            angle_rad,
            low,
            high
        )

        self.joint_trajectory.start(
            start,
            target,
            duration
        )

        self.mode = "JOINT"

    # ========================================================
    # STOP MOTION
    # ========================================================

    def stop_motion(self):

        self.joint_trajectory.cancel()

        self.sync_target_to_tcp()

    # ========================================================
    # CONTROLLER UPDATE
    # ========================================================

    def update(self, dt=DT):

        # ----------------------------------------------------
        # Smooth joint trajectory
        # ----------------------------------------------------

        if self.joint_trajectory.active:

            position, finished = (
                self.joint_trajectory.step(dt)
            )

            if position is not None:

                self.data.qpos[:6] = position

                self.apply_joint_limits()

                mujoco.mj_forward(
                    self.model,
                    self.data
                )

            if finished:
                self.sync_target_to_tcp()

            return

        # ----------------------------------------------------
        # Cartesian inverse kinematics
        # ----------------------------------------------------

        if self.mode in ["WORLD", "TOOL"]:

            tcp = self.get_tcp_position()

            error = (
                self.target_position - tcp
            )

            if np.linalg.norm(error) > POSITION_TOLERANCE:

                self.solve_ik(
                    self.target_position
                )

    # ========================================================
    # WORLD MOVEMENT
    # ========================================================

    def move_world(self, axis, direction):

        if axis not in [0, 1, 2]:
            raise ValueError("Invalid Cartesian axis.")

        self.joint_trajectory.cancel()

        self.target_position[axis] += (
            direction * XYZ_STEP
        )

    # ========================================================
    # TOOL MOVEMENT
    # ========================================================

    def move_tool(self, axis, direction):

        if axis not in [0, 1, 2]:
            raise ValueError("Invalid Cartesian axis.")

        self.joint_trajectory.cancel()

        R = self.get_tcp_rotation()

        local_delta = np.zeros(3)

        local_delta[axis] = (
            direction * XYZ_STEP
        )

        world_delta = R @ local_delta

        self.target_position += world_delta

    # ========================================================
    # DIRECT JOINT MOVEMENT
    # ========================================================

    def move_joint(self, direction):

        self.joint_trajectory.cancel()

        i = self.selected_joint

        self.data.qpos[i] += (
            direction * JOINT_STEP
        )

        self.apply_joint_limits()

        mujoco.mj_forward(
            self.model,
            self.data
        )

        self.sync_target_to_tcp()

    # ========================================================
    # SYNCHRONIZE CARTESIAN TARGET
    # ========================================================

    def sync_target_to_tcp(self):

        mujoco.mj_forward(
            self.model,
            self.data
        )

        self.target_position = (
            self.data.site_xpos[
                self.tcp_id
            ].copy()
        )

        self.last_target_position = (
            self.target_position.copy()
        )

    # ========================================================
    # HOME
    # ========================================================

    def go_home(self):

        self.joint_trajectory.start(
            self.data.qpos[:6].copy(),
            self.home.copy(),
            duration=2.5
        )

        self.mode = "JOINT"

        print("\nSmooth HOME trajectory started.")

    # ========================================================
    # READ ROBOT STATE
    # ========================================================

    def get_state(self):

        mujoco.mj_forward(
            self.model,
            self.data
        )

        tcp = self.data.site_xpos[
            self.tcp_id
        ].copy()

        target = self.target_position.copy()

        return {
            "joint_positions": self.data.qpos[:6].copy(),
            "tcp_position": tcp,
            "target_position": target,
            "position_error": float(
                np.linalg.norm(target - tcp)
            ),
            "mode": self.mode,
            "trajectory_active": (
                self.joint_trajectory.active
            )
        }

    # ========================================================
    # CHANGE MODE
    # ========================================================

    def set_mode(self, mode):

        if mode not in ["JOINT", "WORLD", "TOOL"]:
            raise ValueError(
                "Mode must be JOINT, WORLD, or TOOL."
            )

        self.joint_trajectory.cancel()

        self.mode = mode

        if mode in ["WORLD", "TOOL"]:
            self.sync_target_to_tcp()

        print(f"\nMODE: {self.mode}")

    # ========================================================
    # PROCESS KEYBOARD INPUT
    # ========================================================

    def process_key(self, key):

        if key == "q":
            return False

        # ----------------------------------------------------
        # Mode selection
        # ----------------------------------------------------

        if key == "j":
            self.set_mode("JOINT")
            return True

        if key == "w":
            self.set_mode("WORLD")
            return True

        if key == "t":
            self.set_mode("TOOL")
            return True

        # ----------------------------------------------------
        # HOME
        # ----------------------------------------------------

        if key == "h":
            self.go_home()
            return True

        # ----------------------------------------------------
        # JOINT MODE
        # ----------------------------------------------------

        if self.mode == "JOINT":

            if key in "123456":

                self.selected_joint = (
                    int(key) - 1
                )

                print(
                    "\nSelected joint:",
                    JOINT_NAMES[self.selected_joint]
                )

            elif key == "+":
                self.move_joint(+1)

            elif key == "-":
                self.move_joint(-1)

        # ----------------------------------------------------
        # WORLD MODE
        # ----------------------------------------------------

        elif self.mode == "WORLD":

            if key == "x":
                self.move_world(0, +1)

            elif key == "X":
                self.move_world(0, -1)

            elif key == "y":
                self.move_world(1, +1)

            elif key == "Y":
                self.move_world(1, -1)

            elif key == "z":
                self.move_world(2, +1)

            elif key == "Z":
                self.move_world(2, -1)

        # ----------------------------------------------------
        # TOOL MODE
        # ----------------------------------------------------

        elif self.mode == "TOOL":

            if key == "x":
                self.move_tool(0, +1)

            elif key == "X":
                self.move_tool(0, -1)

            elif key == "y":
                self.move_tool(1, +1)

            elif key == "Y":
                self.move_tool(1, -1)

            elif key == "z":
                self.move_tool(2, +1)

            elif key == "Z":
                self.move_tool(2, -1)

        return True

    # ========================================================
    # STATUS
    # ========================================================

    def print_status(self):

        tcp = self.get_tcp_position()

        target_error = (
            self.target_position - tcp
        )

        error_mm = (
            np.linalg.norm(target_error) * 1000.0
        )

        print(
            f"\r"
            f"Mode: {self.mode:5s} | "
            f"Joint: {self.selected_joint + 1} | "
            f"TCP: "
            f"X={tcp[0]:+.3f} "
            f"Y={tcp[1]:+.3f} "
            f"Z={tcp[2]:+.3f} | "
            f"Err={error_mm:6.2f} mm",
            end="",
            flush=True
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print(" CUSTOM 6-DOF ROBOTIC ARM")
    print(" KINEMATIC CONTROLLER")
    print("=" * 80)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = mujoco.MjModel.from_xml_path(
        MODEL_PATH
    )

    data = mujoco.MjData(model)

    print("\nModel loaded.")

    print("Bodies :", model.nbody)
    print("Joints :", model.njnt)
    print("DOFs   :", model.nv)

    # --------------------------------------------------------
    # Create controller
    # --------------------------------------------------------

    controller = ArmController(
        model,
        data
    )

    # --------------------------------------------------------
    # Controls
    # --------------------------------------------------------

    print("\nCONTROLS")
    print("-" * 80)

    print("j       : JOINT MODE")
    print("w       : WORLD XYZ MODE")
    print("t       : TOOL XYZ MODE")

    print("\nJOINT MODE")
    print("1-6     : Select joint")
    print("+ / -   : Move selected joint")

    print("\nWORLD / TOOL MODE")
    print("x / X   : +X / -X")
    print("y / Y   : +Y / -Y")
    print("z / Z   : +Z / -Z")

    print("\nOTHER")
    print("h       : HOME")
    print("q       : EXIT")

    print("\nCartesian step:",
          XYZ_STEP * 1000, "mm")

    print("Maximum IK joint step:",
          np.rad2deg(MAX_JOINT_STEP), "deg")

    # --------------------------------------------------------
    # Keyboard
    # --------------------------------------------------------

    keyboard = Keyboard()

    # --------------------------------------------------------
    # Viewer
    # --------------------------------------------------------

    print("\nStarting MuJoCo viewer...")

    with mujoco.viewer.launch_passive(
        model,
        data
    ) as viewer:

        keyboard.start()

        try:

            while viewer.is_running():

                # Keyboard input
                key = keyboard.get_key()

                if key is not None:

                    running = controller.process_key(key)

                    if not running:
                        break

                # Run all controller logic
                controller.update(DT)

                # Display status
                controller.print_status()

                # Update viewer
                viewer.sync()

                # Controller rate
                time.sleep(DT)

        finally:

            keyboard.stop()

    print("\n\nController stopped.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
