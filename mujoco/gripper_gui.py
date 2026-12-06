"""Gripper panel (embeddable in the main arm GUI, separate code from the arm)."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QGroupBox, QLabel, QPushButton, QSlider,
    QVBoxLayout, QHBoxLayout
)


class GripperGUI(QGroupBox):

    def __init__(self, gripper, parent=None):

        super().__init__("GRIPPER", parent)

        self.gripper = gripper

        layout = QVBoxLayout()

        buttons = QHBoxLayout()
        open_button = QPushButton("OPEN")
        close_button = QPushButton("CLOSE")
        open_button.clicked.connect(self.gripper.open)
        close_button.clicked.connect(self.gripper.close)
        buttons.addWidget(open_button)
        buttons.addWidget(close_button)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(int(round(gripper.get_opening() * 100)))
        self.slider.valueChanged.connect(
            lambda v: self.gripper.set_opening(v / 100.0)
        )

        self.label = QLabel("Gripper: --")
        self.holding_label = QLabel("Holding: nothing")

        reset_button = QPushButton("RESET OBJECTS")
        reset_button.clicked.connect(self.gripper.reset_objects)

        layout.addLayout(buttons)
        layout.addWidget(self.slider)
        layout.addWidget(self.label)
        layout.addWidget(self.holding_label)
        layout.addWidget(reset_button)

        self.setLayout(layout)

    def refresh(self):
        """Call periodically to sync the slider/labels with the gripper."""

        opening = self.gripper.get_opening()

        if not self.slider.isSliderDown():
            self.slider.blockSignals(True)
            self.slider.setValue(int(round(opening * 100)))
            self.slider.blockSignals(False)

        held = self.gripper.get_held_object()
        self.holding_label.setText(
            f"Holding: {held.replace('object_', '') if held else 'nothing'}"
        )

        self.label.setText(
            f"Opening: {opening * 100:.0f}%   "
            f"Width: {self.gripper.get_width() * 1000:.0f} mm"
        )
