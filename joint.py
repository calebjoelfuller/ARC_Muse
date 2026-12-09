"""
One servo-driven joint (pattern kept from the GPT repo, calebjoelfuller/ARC).

The important property, also from that repo: the mechanical safe limits
are enforced HERE, and a violation raises ValueError. Nothing in
ARC_Muse ever silently clamps a commanded angle the way ARC_Grok's
ServoDriver did - a silent clamp hides a calibration error until the
arm does something surprising with a tool in its gripper.

(The kinematics solver is the one exception: it may clamp internally
while iterating, exactly as ARC_Grok's did, because it never commands
the arm directly - Robot re-validates its output before moving.)
"""


class Joint:
    def __init__(self, name, gpio, servo, safe_min_angle, safe_max_angle,
                 initial_angle=0):
        if not safe_min_angle <= initial_angle <= safe_max_angle:
            raise ValueError(
                f"{name} initial angle {initial_angle} is outside its "
                f"safe limits {safe_min_angle}..{safe_max_angle}."
            )
        self.name = name
        self.gpio = gpio
        self.servo = servo
        self.safe_min_angle = safe_min_angle
        self.safe_max_angle = safe_max_angle
        # Aliases, as in the GPT version, for any caller inspecting limits.
        self.min_angle = safe_min_angle
        self.max_angle = safe_max_angle
        self.angle = initial_angle

    def check(self, angle):
        """Raise ValueError if `angle` is outside the safe limits."""
        if not self.safe_min_angle <= angle <= self.safe_max_angle:
            raise ValueError(
                f"{self.name} angle {angle} must be between "
                f"{self.safe_min_angle} and {self.safe_max_angle}."
            )

    def set_angle(self, angle):
        """Set the servo immediately (Robot's ramp loop calls this)."""
        self.check(angle)
        self.servo.angle = angle
        self.angle = angle

    def detach(self):
        """Stop sending the servo control signal."""
        detach = getattr(self.servo, "detach", None)
        if callable(detach):
            detach()
        else:  # gpiozero: angle None also stops the pulses
            self.servo.angle = None

    def status(self):
        return {
            "name": self.name,
            "gpio": self.gpio,
            "angle": self.angle,
            "safe_min_angle": self.safe_min_angle,
            "safe_max_angle": self.safe_max_angle,
        }
