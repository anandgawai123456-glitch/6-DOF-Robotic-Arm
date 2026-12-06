import json
import time
from pathlib import Path

import numpy as np


class ArmRecorder:

    def __init__(self):
        self.samples = []

        self.recording = False
        self.playing = False
        self.paused = False

        self.record_start_time = 0.0
        self.playback_time = 0.0

    # -----------------------------------------------
    # RECORDING
    # -----------------------------------------------

    def start_recording(self):
        self.samples = []

        self.record_start_time = time.monotonic()

        self.recording = True
        self.playing = False
        self.paused = False

    def record_sample(self, joint_positions, tcp_position):

        if not self.recording:
            return

        elapsed = time.monotonic() - self.record_start_time

        self.samples.append({
            "time": elapsed,
            "joints": np.asarray(
                joint_positions, dtype=float
            ).tolist(),
            "tcp": np.asarray(
                tcp_position, dtype=float
            ).tolist()
        })

    def stop_recording(self):
        self.recording = False

        return len(self.samples)

    # -----------------------------------------------
    # SAVE / LOAD
    # -----------------------------------------------

    def save(self, filepath):

        if not self.samples:
            raise ValueError("There is no recorded motion to save.")

        data = {
            "format": "6dof_arm_motion",
            "version": 1,
            "sample_count": len(self.samples),
            "samples": self.samples
        }

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w") as file:
            json.dump(data, file, indent=4)

    def load(self, filepath):

        with Path(filepath).open("r") as file:
            data = json.load(file)

        if data.get("format") != "6dof_arm_motion":
            raise ValueError("Invalid robotic arm recording file.")

        samples = data.get("samples", [])

        if not samples:
            raise ValueError("Recording contains no motion samples.")

        for sample in samples:
            if (
                len(sample["joints"]) != 6
                or len(sample["tcp"]) != 3
            ):
                raise ValueError("Invalid sample dimensions.")

        self.samples = samples

        self.recording = False
        self.playing = False
        self.paused = False
        self.playback_time = 0.0

    # -----------------------------------------------
    # PLAYBACK
    # -----------------------------------------------

    def start_playback(self):

        if len(self.samples) < 2:
            raise ValueError("Record at least two samples before playback.")

        self.recording = False
        self.playing = True
        self.paused = False
        self.playback_time = 0.0

    def playback_step(self, dt):

        if not self.playing:
            return None, False

        if not self.paused:
            self.playback_time += max(0.0, dt)

        times = [
            sample["time"]
            for sample in self.samples
        ]

        duration = times[-1]

        if self.playback_time >= duration:
            self.playback_time = duration
            self.playing = False
            self.paused = False

            return np.asarray(
                self.samples[-1]["joints"],
                dtype=float
            ), True

        index = int(
            np.searchsorted(times, self.playback_time)
        )

        index = max(1, min(index, len(self.samples) - 1))

        previous = self.samples[index - 1]
        following = self.samples[index]

        t0 = previous["time"]
        t1 = following["time"]

        if t1 <= t0:
            ratio = 1.0
        else:
            ratio = (
                (self.playback_time - t0)
                / (t1 - t0)
            )

        q0 = np.asarray(previous["joints"], dtype=float)
        q1 = np.asarray(following["joints"], dtype=float)

        joints = q0 + ratio * (q1 - q0)

        return joints, False

    def pause_playback(self):
        if self.playing:
            self.paused = True

    def resume_playback(self):
        if self.playing:
            self.paused = False

    def reset_playback(self):
        self.playing = False
        self.paused = False
        self.playback_time = 0.0

    @property
    def duration(self):
        if len(self.samples) < 2:
            return 0.0

        return float(self.samples[-1]["time"])
