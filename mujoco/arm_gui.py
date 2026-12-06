import sys
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QSlider, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QComboBox, QFileDialog, QMessageBox,
    QScrollArea, QDoubleSpinBox
)

from gripper_controller import GripperController
from gripper_gui import GripperGUI
from pick_place_sequencer import PickPlaceSequencer
from arm_controller import (
    ArmController,
    JOINT_NAMES,
    XYZ_STEP
)

from arm_recorder import ArmRecorder


class ArmGUI(QWidget):

    def __init__(self):

        super().__init__()

        self.setWindowTitle("6-DOF Robotic Arm Control Station")
        self.setMinimumSize(700, 500)
        self.resize(1150, 950)

        # ---------------------------------------------
        # LOAD MUJOCO MODEL
        # ---------------------------------------------

        model_path = Path(__file__).with_name("robotic_arm.xml")

        self.model = mujoco.MjModel.from_xml_path(
            str(model_path)
        )

        self.data = mujoco.MjData(self.model)

        # ---------------------------------------------
        # CONTROLLER
        # ---------------------------------------------

        self.controller = ArmController(
            self.model,
            self.data
        )

        # ---------------------------------------------
        # GRIPPER (separate controller + window)
        # ---------------------------------------------

        self.gripper = GripperController(self.model, self.data)
        self.gripper_gui = GripperGUI(self.gripper)

        self.sequencer = PickPlaceSequencer(
            self.model, self.data,
            self.controller, self.gripper
        )

        # ---------------------------------------------
        # MUJOCO VIEWER
        # ---------------------------------------------

        self.viewer = mujoco.viewer.launch_passive(
            self.model,
            self.data
        )

        # ---------------------------------------------
        # RECORDER
        # ---------------------------------------------

        self.recorder = ArmRecorder()

        self.joint_sliders = []
        self.joint_labels = []

        self.build_interface()

        # ---------------------------------------------
        # UPDATE LOOP
        # ---------------------------------------------

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_robot)
        self.timer.start(20)

    # =====================================================
    # INTERFACE
    # =====================================================

    def build_interface(self):

        main_layout = QVBoxLayout()

        title = QLabel("6-DOF ROBOTIC ARM")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("""
            font-size: 25px;
            font-weight: bold;
            padding: 12px;
            color: #00d4ff;
        """)

        subtitle = QLabel(
            "MuJoCo Simulation | Kinematic Control System"
        )
        subtitle.setAlignment(Qt.AlignCenter)

        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)

        content = QHBoxLayout()

        # LEFT SIDE
        left_layout = QVBoxLayout()

        left_layout.addWidget(self.create_joint_panel())
        left_layout.addWidget(self.create_cartesian_panel())

        # RIGHT SIDE
        right_layout = QVBoxLayout()

        right_layout.addWidget(self.create_robot_panel())
        right_layout.addWidget(self.gripper_gui)
        right_layout.addWidget(self.create_pick_place_panel())
        right_layout.addWidget(self.create_recorder_panel())
        right_layout.addWidget(self.create_status_panel())

        content.addLayout(left_layout, 3)
        content.addLayout(right_layout, 2)

        main_layout.addLayout(content)

        footer = QLabel(
            "Simulation only | Software stop is not a safety-rated emergency stop"
        )

        footer.setAlignment(Qt.AlignCenter)
        footer.setStyleSheet(
            "color: #ffbd59; padding: 8px;"
        )

        main_layout.addWidget(footer)

        container = QWidget()
        container.setLayout(main_layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(container)
        scroll.setFrameShape(QScrollArea.NoFrame)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        self.setStyleSheet("""
            QWidget {
                background-color: #151a23;
                color: #e8edf5;
                font-size: 13px;
            }

            QGroupBox {
                border: 1px solid #344256;
                border-radius: 8px;
                margin-top: 12px;
                padding: 10px;
                font-weight: bold;
                color: #00d4ff;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 5px;
            }

            QPushButton {
                background-color: #263449;
                border: 1px solid #40536d;
                border-radius: 5px;
                padding: 9px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #176b87;
            }

            QSlider::groove:horizontal {
                height: 6px;
                background: #344256;
                border-radius: 3px;
            }

            QSlider::handle:horizontal {
                background: #00d4ff;
                width: 15px;
                margin: -6px 0;
                border-radius: 7px;
            }

            QComboBox {
                background-color: #263449;
                padding: 7px;
                border: 1px solid #40536d;
                border-radius: 4px;
            }
        """)

    # =====================================================
    # JOINT PANEL
    # =====================================================

    def create_joint_panel(self):

        group = QGroupBox("JOINT CONTROL")

        layout = QGridLayout()

        layout.addWidget(QLabel("Joint"), 0, 0)
        layout.addWidget(QLabel("Position"), 0, 1)
        layout.addWidget(QLabel("Angle"), 0, 2)

        for i in range(6):

            name = QLabel(JOINT_NAMES[i])

            slider = QSlider(Qt.Horizontal)

            low = self.model.jnt_range[i, 0]
            high = self.model.jnt_range[i, 1]

            slider.setRange(
                int(np.floor(np.rad2deg(low) * 10)),
                int(np.ceil(np.rad2deg(high) * 10))
            )

            angle = np.rad2deg(self.data.qpos[i])

            slider.setValue(
                int(round(angle * 10))
            )

            angle_label = QLabel(
                f"{angle:.1f}°"
            )

            slider.valueChanged.connect(
                lambda value, index=i:
                self.set_joint(index, value)
            )

            self.joint_sliders.append(slider)
            self.joint_labels.append(angle_label)

            layout.addWidget(name, i + 1, 0)
            layout.addWidget(slider, i + 1, 1)
            layout.addWidget(angle_label, i + 1, 2)

        group.setLayout(layout)

        return group

    # =====================================================
    # CARTESIAN PANEL
    # =====================================================

    def create_cartesian_panel(self):

        group = QGroupBox("CARTESIAN CONTROL")

        layout = QVBoxLayout()

        self.mode_selector = QComboBox()

        self.mode_selector.addItems([
            "WORLD",
            "TOOL"
        ])

        self.mode_selector.currentTextChanged.connect(
            self.change_mode
        )

        layout.addWidget(QLabel("Reference Frame"))
        layout.addWidget(self.mode_selector)

        grid = QGridLayout()

        directions = [
            ("+X", 0, +1),
            ("-X", 0, -1),
            ("+Y", 1, +1),
            ("-Y", 1, -1),
            ("+Z", 2, +1),
            ("-Z", 2, -1)
        ]

        for index, (label, axis, direction) in enumerate(directions):

            button = QPushButton(label)

            button.clicked.connect(
                lambda checked=False, a=axis, d=direction:
                self.cartesian_move(a, d)
            )

            grid.addWidget(
                button,
                index // 2,
                index % 2
            )

        layout.addLayout(grid)

        layout.addWidget(QLabel("Movement per click (smooth quintic move)"))

        self.step_selector = QComboBox()
        self.step_selector.addItems(["5 mm", "10 mm", "20 mm", "50 mm", "100 mm"])
        self.step_selector.setCurrentText("20 mm")
        layout.addWidget(self.step_selector)

        layout.addWidget(QLabel("Go to XYZ (m)"))

        xyz_row = QHBoxLayout()
        self.goto_boxes = []
        for axis_name in "XYZ":
            box = QDoubleSpinBox()
            box.setRange(-3.0, 3.0)
            box.setDecimals(3)
            box.setSingleStep(0.01)
            box.setPrefix(axis_name + " ")
            self.goto_boxes.append(box)
            xyz_row.addWidget(box)
        layout.addLayout(xyz_row)

        goto_row = QHBoxLayout()
        use_button = QPushButton("USE CURRENT")
        use_button.clicked.connect(self.fill_goto_current)
        go_button = QPushButton("GO TO XYZ")
        go_button.clicked.connect(self.goto_xyz)
        goto_row.addWidget(use_button)
        goto_row.addWidget(go_button)
        layout.addLayout(goto_row)
        self.fill_goto_current()

        group.setLayout(layout)

        return group

    # =====================================================
    # ROBOT ACTIONS
    # =====================================================

    def create_robot_panel(self):

        group = QGroupBox("ROBOT ACTIONS")

        layout = QVBoxLayout()

        home_button = QPushButton("HOME POSITION")
        home_button.clicked.connect(self.go_home)

        stop_button = QPushButton("STOP MOTION")

        stop_button.setStyleSheet("""
            QPushButton {
                background-color: #a83232;
                color: white;
                padding: 12px;
            }

            QPushButton:hover {
                background-color: #d64545;
            }
        """)

        stop_button.clicked.connect(self.stop_motion)

        layout.addWidget(home_button)
        layout.addWidget(stop_button)

        group.setLayout(layout)

        return group

    # =====================================================
    # RECORDER PANEL
    # =====================================================

    def create_recorder_panel(self):

        group = QGroupBox("MOTION RECORDER")

        layout = QGridLayout()

        self.record_button = QPushButton("● RECORD")
        self.stop_record_button = QPushButton("STOP RECORDING")
        self.save_button = QPushButton("SAVE")
        self.load_button = QPushButton("LOAD")
        self.play_button = QPushButton("▶ PLAY")
        self.pause_button = QPushButton("PAUSE")
        self.reset_button = QPushButton("RESET")

        self.record_button.clicked.connect(
            self.start_recording
        )

        self.stop_record_button.clicked.connect(
            self.stop_recording
        )

        self.save_button.clicked.connect(
            self.save_recording
        )

        self.load_button.clicked.connect(
            self.load_recording
        )

        self.play_button.clicked.connect(
            self.play_recording
        )

        self.pause_button.clicked.connect(
            self.pause_recording
        )

        self.reset_button.clicked.connect(
            self.reset_recording
        )

        buttons = [
            self.record_button,
            self.stop_record_button,
            self.save_button,
            self.load_button,
            self.play_button,
            self.pause_button,
            self.reset_button
        ]

        for index, button in enumerate(buttons):

            layout.addWidget(
                button,
                index // 2,
                index % 2
            )

        # PLAYBACK SPEED

        layout.addWidget(
            QLabel("Playback Speed"),
            4, 0
        )

        self.speed_selector = QComboBox()

        self.speed_selector.addItems([
            "0.25x",
            "0.5x",
            "0.75x",
            "1.0x"
        ])

        self.speed_selector.setCurrentText("0.5x")

        layout.addWidget(
            self.speed_selector,
            4, 1
        )

        # RECORDER STATUS

        self.recording_label = QLabel(
            "Recorder: READY"
        )

        layout.addWidget(
            self.recording_label,
            5, 0, 1, 2
        )

        group.setLayout(layout)

        return group

    # =====================================================
    # STATUS PANEL
    # =====================================================

    def create_status_panel(self):

        group = QGroupBox("LIVE ROBOT STATUS")

        layout = QVBoxLayout()

        self.mode_label = QLabel("Mode: WORLD")
        self.tcp_label = QLabel("TCP Position: --")
        self.error_label = QLabel("Position Error: --")
        self.target_label = QLabel("Target: --")
        self.status_label = QLabel("STATUS: READY")

        for label in [
            self.mode_label,
            self.tcp_label,
            self.target_label,
            self.error_label,
            self.status_label
        ]:

            label.setStyleSheet(
                "padding: 6px; font-size: 13px;"
            )

            layout.addWidget(label)

        group.setLayout(layout)

        return group

    # =====================================================
    # JOINT MOVEMENT
    # =====================================================

    def set_joint(self, index, value):

        if self.recorder.playing:
            return

        angle = value / 10.0

        self.controller.stop_motion()

        self.data.qpos[index] = np.deg2rad(angle)

        self.controller.apply_joint_limits()

        mujoco.mj_forward(
            self.model,
            self.data
        )

        self.controller.sync_target_to_tcp()

        self.joint_labels[index].setText(
            f"{angle:.1f}°"
        )

    # =====================================================
    # CARTESIAN MOVEMENT
    # =====================================================

    def cartesian_move(self, axis, direction):

        if self.recorder.playing or self.sequencer.active:
            return

        step = float(self.step_selector.currentText().split()[0]) / 1000.0

        delta = np.zeros(3)
        delta[axis] = direction * step

        if self.controller.mode == "TOOL":
            delta = self.controller.get_tcp_rotation() @ delta

        # Aim from the end of the running move so rapid clicks accumulate
        base = self.controller.get_tcp_position()
        if self.controller.joint_trajectory.active:
            base = self.controller.target_position

        target = base + delta

        if self.controller.move_to_cartesian(target):
            self.controller.target_position = target.copy()
            self.status_label.setText("STATUS: SMOOTH CARTESIAN MOVE")
        else:
            self.status_label.setText("STATUS: TARGET NOT REACHABLE")

    def fill_goto_current(self):

        tcp = self.controller.get_tcp_position()

        for box, value in zip(self.goto_boxes, tcp):
            box.setValue(float(value))

    def goto_xyz(self):

        if self.recorder.playing or self.sequencer.active:
            return

        target = np.array([box.value() for box in self.goto_boxes])

        if self.controller.move_to_cartesian(target):
            self.controller.target_position = target.copy()
            self.status_label.setText("STATUS: MOVING TO XYZ")
        else:
            self.status_label.setText("STATUS: TARGET NOT REACHABLE")

    # =====================================================
    # PICK & PLACE PANEL
    # =====================================================

    def create_pick_place_panel(self):

        group = QGroupBox("PICK & PLACE (AUTOMATIC)")

        layout = QVBoxLayout()

        self.object_selector = QComboBox()
        for name in self.gripper.objects:
            self.object_selector.addItem(name.replace("object_", ""), name)

        pick_button = QPushButton("PICK")
        pick_button.clicked.connect(
            lambda: self.run_sequence(place=False)
        )

        both_button = QPushButton("PICK && PLACE ON PAD")
        both_button.clicked.connect(
            lambda: self.run_sequence(place=True)
        )

        cancel_button = QPushButton("CANCEL SEQUENCE")
        cancel_button.clicked.connect(self.cancel_sequence)

        self.sequence_label = QLabel("Sequence: idle")

        layout.addWidget(QLabel("Object"))
        layout.addWidget(self.object_selector)
        layout.addWidget(pick_button)
        layout.addWidget(both_button)
        layout.addWidget(cancel_button)
        layout.addWidget(self.sequence_label)

        group.setLayout(layout)

        return group

    def run_sequence(self, place):

        if self.recorder.playing or self.sequencer.active:
            return

        name = self.object_selector.currentData()

        if self.gripper.get_held_object():
            self.status_label.setText("STATUS: GRIPPER ALREADY HOLDING")
            return

        ok = (
            self.sequencer.pick_and_place(name) if place
            else self.sequencer.pick(name)
        )

        self.status_label.setText(
            "STATUS: SEQUENCE STARTED" if ok
            else f"STATUS: {self.sequencer.message.upper()}"
        )

    def cancel_sequence(self):

        self.sequencer.cancel()
        self.controller.sync_target_to_tcp()
        self.status_label.setText("STATUS: SEQUENCE CANCELLED")

    # =====================================================
    # MODE
    # =====================================================

    def change_mode(self, mode):

        if self.recorder.playing:
            return

        self.controller.set_mode(mode)

        self.mode_label.setText(
            f"Mode: {mode}"
        )

    # =====================================================
    # HOME
    # =====================================================

    def go_home(self):

        if self.recorder.playing:
            return

        self.sequencer.cancel()
        self.controller.go_home()

        self.status_label.setText(
            "STATUS: MOVING HOME"
        )

    # =====================================================
    # STOP
    # =====================================================

    def stop_motion(self):

        self.sequencer.cancel()

        self.recorder.reset_playback()

        self.controller.stop_motion()

        self.controller.sync_target_to_tcp()

        self.pause_button.setText("PAUSE")

        self.recording_label.setText(
            "Recorder: READY"
        )

        self.status_label.setText(
            "STATUS: MOTION STOPPED"
        )

    # =====================================================
    # START RECORDING
    # =====================================================

    def start_recording(self):

        if self.recorder.playing:
            QMessageBox.warning(
                self,
                "Playback active",
                "Stop playback before recording."
            )
            return

        self.controller.stop_motion()

        self.recorder.start_recording()

        self.recording_label.setText(
            "Recorder: RECORDING"
        )

        self.status_label.setText(
            "STATUS: RECORDING"
        )

    # =====================================================
    # STOP RECORDING
    # =====================================================

    def stop_recording(self):

        count = self.recorder.stop_recording()

        self.recording_label.setText(
            f"Recorder: STOPPED | {count} samples"
        )

        self.status_label.setText(
            "STATUS: RECORDING STOPPED"
        )

    # =====================================================
    # SAVE RECORDING
    # =====================================================

    def save_recording(self):

        if not self.recorder.samples:

            QMessageBox.warning(
                self,
                "No recording",
                "Record some movement before saving."
            )

            return

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Save Robot Motion",
            "robot_motion.json",
            "JSON Files (*.json)"
        )

        if not filepath:
            return

        try:

            self.recorder.save(filepath)

            QMessageBox.information(
                self,
                "Saved",
                "Robot motion saved successfully."
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Save Error",
                str(error)
            )

    # =====================================================
    # LOAD RECORDING
    # =====================================================

    def load_recording(self):

        if self.recorder.recording or self.recorder.playing:

            QMessageBox.warning(
                self,
                "Recorder busy",
                "Stop recording or playback before loading."
            )

            return

        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Load Robot Motion",
            "",
            "JSON Files (*.json)"
        )

        if not filepath:
            return

        try:

            self.recorder.load(filepath)

            self.recording_label.setText(
                f"Recorder: LOADED | {len(self.recorder.samples)} samples"
            )

            QMessageBox.information(
                self,
                "Loaded",
                "Robot motion loaded successfully."
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Load Error",
                str(error)
            )

    # =====================================================
    # PLAY RECORDING
    # =====================================================

    def play_recording(self):

        if self.recorder.recording:

            QMessageBox.warning(
                self,
                "Recording active",
                "Stop recording before playback."
            )

            return

        try:

            self.controller.stop_motion()

            self.recorder.start_playback()

            self.controller.set_mode("JOINT")

            self.pause_button.setText("PAUSE")

            self.status_label.setText(
                "STATUS: PLAYING RECORDED MOTION"
            )

            self.recording_label.setText(
                "Recorder: PLAYING"
            )

        except Exception as error:

            QMessageBox.warning(
                self,
                "Playback Error",
                str(error)
            )

    # =====================================================
    # PAUSE / RESUME
    # =====================================================

    def pause_recording(self):

        if not self.recorder.playing:
            return

        if self.recorder.paused:

            self.recorder.resume_playback()

            self.pause_button.setText("PAUSE")

            self.status_label.setText(
                "STATUS: PLAYBACK RESUMED"
            )

        else:

            self.recorder.pause_playback()

            self.pause_button.setText("RESUME")

            self.status_label.setText(
                "STATUS: PLAYBACK PAUSED"
            )

    # =====================================================
    # RESET PLAYBACK
    # =====================================================

    def reset_recording(self):

        self.recorder.reset_playback()

        self.controller.stop_motion()
        self.controller.sync_target_to_tcp()

        self.pause_button.setText("PAUSE")

        self.recording_label.setText(
            "Recorder: READY"
        )

        self.status_label.setText(
            "STATUS: PLAYBACK RESET"
        )

    # =====================================================
    # UPDATE JOINT SLIDERS
    # =====================================================

    def refresh_sliders(self):

        for i in range(6):

            angle = np.rad2deg(
                self.data.qpos[i]
            )

            slider = self.joint_sliders[i]

            slider.blockSignals(True)

            slider.setValue(
                int(round(angle * 10))
            )

            slider.blockSignals(False)

            self.joint_labels[i].setText(
                f"{angle:.1f}°"
            )

    # =====================================================
    # MAIN UPDATE LOOP
    # =====================================================

    def update_robot(self):

        if not self.viewer.is_running():

            self.close()
            return

        # ---------------------------------------------
        # PLAYBACK
        # ---------------------------------------------

        if self.recorder.playing:

            speed = float(
                self.speed_selector.currentText().replace("x", "")
            )

            positions, finished = self.recorder.playback_step(
                0.02,
                speed=speed
            )

            if positions is not None:

                self.controller.apply_recorded_joints(
                    positions
                )

            if finished:

                self.controller.sync_target_to_tcp()

                self.recording_label.setText(
                    "Recorder: PLAYBACK COMPLETE"
                )

                self.pause_button.setText("PAUSE")

                self.status_label.setText(
                    "STATUS: PLAYBACK COMPLETE"
                )

        # ---------------------------------------------
        # NORMAL CONTROLLER + RECORDING
        # ---------------------------------------------

        else:

            self.sequencer.update(0.02)
            self.controller.update(0.02)

            if self.recorder.recording:

                state = self.controller.get_state()

                self.recorder.record_sample(
                    state["joint_positions"],
                    state["tcp_position"]
                )

        # ---------------------------------------------
        # GRIPPER
        # ---------------------------------------------

        self.gripper.update(0.02)
        self.gripper_gui.refresh()
        self.sequence_label.setText(
            f"Sequence: {self.sequencer.message}"
        )

        # ---------------------------------------------
        # VIEWER
        # ---------------------------------------------

        self.viewer.sync()

        # ---------------------------------------------
        # INTERFACE
        # ---------------------------------------------

        self.refresh_sliders()

        state = self.controller.get_state()

        tcp = state["tcp_position"]
        target = state["target_position"]

        error = state["position_error"] * 1000.0

        self.mode_label.setText(
            f"Mode: {state['mode']}"
        )

        self.tcp_label.setText(
            f"TCP Position (m):\n"
            f"X: {tcp[0]:+.4f}   "
            f"Y: {tcp[1]:+.4f}   "
            f"Z: {tcp[2]:+.4f}"
        )

        self.target_label.setText(
            f"Target (m):\n"
            f"X: {target[0]:+.4f}   "
            f"Y: {target[1]:+.4f}   "
            f"Z: {target[2]:+.4f}"
        )

        self.error_label.setText(
            f"Position Error: {error:.2f} mm"
        )

    # =====================================================
    # CLOSE
    # =====================================================

    def closeEvent(self, event):

        self.timer.stop()

        self.recorder.stop_recording()
        self.recorder.reset_playback()

        self.controller.stop_motion()

        if self.viewer.is_running():
            self.viewer.close()

        event.accept()


# =========================================================
# MAIN
# =========================================================

def main():

    app = QApplication(sys.argv)

    app.setStyle("Fusion")

    window = ArmGUI()

    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":

    main()
