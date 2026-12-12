"""
Hardware seam for ARC.

Everything that touches a real GPIO pin goes through here, so the rest
of the code can run anywhere:

- Real mode: gpiozero AngularServo on a shared pigpio pin factory
  (hardware-timed pulses, no software-PWM jitter).
- Simulation mode (--sim): MockServo, a drop-in stand-in that records
  every angle it is given. The whole stack - CLI, safety, kinematics,
  tests - runs with no Pi, no pigpiod, no servos.

gpiozero/pigpio are imported lazily inside create_servo(), never at
module import time, so importing this file is always safe.
"""


class MockServo:
    """Stand-in for gpiozero.AngularServo used in simulation mode."""

    def __init__(self, pin, min_pw=None, max_pw=None):
        self.pin = pin
        self.min_pw = min_pw
        self.max_pw = max_pw
        self._angle = None
        # Starts detached, like the real servo (initial_angle=None):
        # no pulses until the first commanded angle.
        self.detached = True
        # Every angle ever commanded, in order. Tests use this to prove
        # e.g. the gripper never went past an object's grasp angle.
        self.history = []

    @property
    def angle(self):
        return self._angle

    @angle.setter
    def angle(self, value):
        self._angle = value
        self.detached = False
        if value is not None:
            self.history.append(float(value))

    def detach(self):
        self.detached = True
        self._angle = None


_factory = None


def _pigpio_factory():
    """One shared pigpio pin factory for all servos (real mode only)."""
    global _factory
    if _factory is None:
        from gpiozero.pins.pigpio import PiGPIOFactory

        _factory = PiGPIOFactory()
    return _factory


def create_servo(pin, min_pw=0.0005, max_pw=0.0025, sim=False):
    """Create one servo on `pin` in the native -90..+90 angle range."""
    if sim:
        return MockServo(pin, min_pw, max_pw)
    from gpiozero import AngularServo

    return AngularServo(
        pin,
        min_angle=-90,
        max_angle=90,
        min_pulse_width=min_pw,
        max_pulse_width=max_pw,
        pin_factory=_pigpio_factory(),
        # CRITICAL: gpiozero's default initial_angle is 0, which starts
        # sending 1.5 ms pulses the moment the servo object is created -
        # on the first real run (2026-12-12) the arm jumped to the 0 deg
        # inverse-L on startup. None = detached, no pulses at all until
        # the first commanded angle (wake's ramp, starting at REST).
        initial_angle=None,
    )
