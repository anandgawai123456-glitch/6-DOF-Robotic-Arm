import numpy as np


class QuinticTrajectory:
    """
    Smooth trajectory generator using quintic interpolation.

    Starts and ends with zero velocity and zero acceleration.
    """

    def __init__(self):
        self.start_position = None
        self.target_position = None
        self.duration = 0.0
        self.elapsed = 0.0
        self.active = False

    def start(self, start_position, target_position, duration=2.0):
        if duration <= 0:
            raise ValueError("Duration must be greater than zero.")

        self.start_position = np.asarray(
            start_position, dtype=float
        ).copy()

        self.target_position = np.asarray(
            target_position, dtype=float
        ).copy()

        if self.start_position.shape != self.target_position.shape:
            raise ValueError("Start and target positions must have the same shape.")

        self.duration = float(duration)
        self.elapsed = 0.0
        self.active = True

    def step(self, dt):
        if not self.active:
            return None, False

        if dt < 0:
            raise ValueError("Time step cannot be negative.")

        self.elapsed = min(
            self.elapsed + dt,
            self.duration
        )

        t = self.elapsed / self.duration

        # Quintic time scaling
        s = 10 * t**3 - 15 * t**4 + 6 * t**5

        position = (
            self.start_position
            + (self.target_position - self.start_position) * s
        )

        if self.elapsed >= self.duration:
            self.active = False
            return self.target_position.copy(), True

        return position, False

    def cancel(self):
        self.active = False
