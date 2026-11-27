"""Virtual pedal and steering controls driven by the duration of a key press."""

import math
from dataclasses import dataclass


def _approach(current, target, rate, dt):
    change = max(-rate * dt, min(rate * dt, target - current))
    return current + change


@dataclass
class DriftKeyboard:
    """Control values are normalized. All rates are measured per simulated second."""

    pedal: float = 0.0
    steering: float = 0.0
    brake_pressure: float = 0.0

    def update(self, dt, speed, *, drive=0, steer=0, brake=False, handbrake=False):
        """Return signed pedal, steering and rear handbrake for one physics tick."""
        pedal_target = 0 if brake else drive
        self.pedal = _approach(self.pedal, pedal_target, 2.0 if pedal_target else 4.0, dt)
        self.steering = _approach(self.steering, steer, 3.0 if steer else 4.0, dt)
        self.brake_pressure = _approach(self.brake_pressure, float(brake), 6.0, dt)

        pedal = self.pedal
        if self.brake_pressure:
            # The service brake opposes travel and holds zero, even with W or S held.
            pedal = -math.copysign(self.brake_pressure, speed) if speed else 0.0
        return pedal, self.steering, float(handbrake)
