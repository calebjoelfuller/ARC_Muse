"""
The ARC robot: joints, ramped synchronised motion, poses, gripper,
and the safety hooks.

Design rules (the whole point of ARC_Muse, from the Dec 2026 audit):

- NO motion on startup, NO auto-home. Robot() only builds objects and
  records where the software *believes* the arm is. Per Caleb
  (2026-12-12), the arm is parked folded at the REST pose, so startup
  assumes REST - verify the arm is actually folded before waking it.
  "Wake" (safety.arm() + home()) is the activation: it rises to the
  HOME pose - shoulder angled back, forearm straight out - the
  "basic alert" position that shows ARC is on. Sleep and shutdown
  return it to REST. Every motion method calls require_armed().

- Safe limits RAISE (GPT repo pattern). move_all() validates every
  target before anything moves, so a bad pose fails atomically instead
  of half-moving and then complaining.

- Motion has two user modes. Smooth is the default: synchronised
  S-curve velocity ramps, cruise on longer moves, a deliberately
  noticeable deceleration, and absolute-deadline updates. Full sends
  the target angle straight to each servo and lets its internal
  controller do the work, for Caleb's powerful/snappy raw feel.
  Wake/sleep/idle, gripper motion, sequences and bench fetch/return
  always use Smooth; Full is for direct moves Caleb commands.

- The gripper is a DS3225: -58 = fully open, 0 = ALREADY loosely
  closed. grasp(object) closes in small steps to that object's own
  grasp_angle from config - and refuses any grasp angle above the
  loosely-closed angle. There is no hard "close" preset; ARC_Grok's
  close=20 is the burnout mechanism this repo exists to remove.
"""

import json
import math
import threading
import time
from pathlib import Path

from current_sensor import INA219Reader
from hardware import create_servo
from joint import Joint
from safety import DisarmedError, SafetySupervisor  # noqa: F401  (re-export)

JOINT_ORDER = ["base", "shoulder", "elbow", "wrist_pitch", "wrist_roll",
               "gripper"]


def load_config(config_path="config.json"):
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Robot configuration not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


MOTION_PROFILES = ("full", "smooth")
MOTION_PROFILE_ALIASES = {
    "full": "full",
    "raw": "full",
    "power": "full",
    "smooth": "smooth",
    # Names from the A/B prototype, retained as friendly aliases.
    "scurve": "smooth",
    "sine": "smooth",
    "smootherstep": "smooth",
}


def normalize_motion_profile(profile):
    """Return canonical full/smooth, or None for an unknown name."""
    return MOTION_PROFILE_ALIASES.get(str(profile).strip().lower())


class MotionStoppedError(RuntimeError):
    """Raised when a cooperative stop interrupts motion.

    The servos keep their last commanded pulse, so ARC holds position
    rather than detaching and dropping under gravity.
    """


def validate_config(config):
    """Fail early on config errors that could move ARC wrongly."""
    errors = []
    if not isinstance(config, dict):
        raise ValueError("Invalid ARC config: top level must be an object")

    joints = config.get("joints")
    if not isinstance(joints, dict) or not joints:
        errors.append("joints must be a non-empty object")
        joints = {}
    pins = {}
    for name, cfg in joints.items():
        if not isinstance(cfg, dict):
            errors.append(f"joint {name} must be an object")
            continue
        pin = cfg.get("pin")
        if not isinstance(pin, int) or isinstance(pin, bool):
            errors.append(f"joint {name} pin must be an integer")
        elif pin in pins:
            errors.append(
                f"joints {pins[pin]} and {name} share GPIO pin {pin}")
        else:
            pins[pin] = name
        try:
            lo = float(cfg["min_angle"])
            hi = float(cfg["max_angle"])
            if lo >= hi:
                errors.append(f"joint {name} min_angle must be below max_angle")
        except (KeyError, TypeError, ValueError):
            errors.append(f"joint {name} needs numeric min/max angles")

    poses = config.get("poses", {})
    if not isinstance(poses, dict):
        errors.append("poses must be an object")
        poses = {}
    for pose_name, pose in poses.items():
        if not isinstance(pose, dict):
            errors.append(f"pose {pose_name} must be an object")
            continue
        for joint, angle in pose.items():
            if joint not in joints:
                errors.append(f"pose {pose_name} uses unknown joint {joint}")
                continue
            try:
                lo = float(joints[joint]["min_angle"])
                hi = float(joints[joint]["max_angle"])
                if not lo <= float(angle) <= hi:
                    errors.append(
                        f"pose {pose_name} {joint}={angle} is outside "
                        f"{lo}..{hi}")
            except (KeyError, TypeError, ValueError):
                pass  # already reported above

    motion = config.get("motion", {})
    if not isinstance(motion, dict):
        errors.append("motion must be an object")
        motion = {}
    profile = normalize_motion_profile(motion.get("profile", "smooth"))
    if profile is None:
        errors.append(f"motion.profile must be one of {MOTION_PROFILES}")
    for key in ("deg_per_s", "max_velocity_deg_s",
                "max_acceleration_deg_s2", "max_deceleration_deg_s2",
                "min_duration_s", "max_duration_s", "step_s"):
        if key in motion:
            try:
                if float(motion[key]) <= 0:
                    errors.append(f"motion.{key} must be positive")
            except (TypeError, ValueError):
                errors.append(f"motion.{key} must be numeric")

    idle = ((config.get("personality", {}) or {}).get("idle", {}) or {})
    if isinstance(idle, dict):
        thresholds = []
        for key in ("first_after_s", "curious_after_s", "bored_after_s"):
            if key in idle:
                try:
                    thresholds.append(float(idle[key]))
                except (TypeError, ValueError):
                    errors.append(f"personality.idle.{key} must be numeric")
        if thresholds != sorted(thresholds):
            errors.append("personality idle thresholds must increase")

    gripper = config.get("gripper", {}) or {}
    loosely_closed = gripper.get("loosely_closed_angle", 0)
    objects = config.get("objects", {})
    if isinstance(objects, dict):
        for name, obj in objects.items():
            if not isinstance(obj, dict) or "grasp_angle" not in obj:
                errors.append(f"object {name} needs a grasp_angle")
                continue
            try:
                if float(obj["grasp_angle"]) > float(loosely_closed):
                    errors.append(
                        f"object {name} grasp_angle is past loosely-closed")
            except (TypeError, ValueError):
                errors.append(f"object {name} grasp_angle must be numeric")

    if errors:
        raise ValueError("Invalid ARC config: " + "; ".join(errors))
    return config


def _smootherstep(t):
    """Legacy easing: zero velocity AND zero acceleration at both ends.

    Mathematically very smooth, but it creeps for a long time at each
    end and then surges through the middle (peak velocity is 1.875x
    the average). On ARC that can feel stepped or shaky: the first
    commanded increments are below servo deadband/backlash, then the
    target runs away and the servo chases it in pulses.
    """
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6 - 15) + 10)


def _sine_ease(t):
    """Raised-cosine position profile (sinusoidal velocity)."""
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _velocity_ramp_integral(u):
    """Integral of the S-curve velocity ramp shape.

    The velocity shape is f(u) = u + 4u^3 - 7u^4 + 3u^5. It starts
    with finite acceleration and zero jerk, reaches useful velocity
    quickly, then tapers acceleration to zero at cruise. A literal
    raised-cosine velocity ramp was too gentle at the start: ARC
    crept below servo deadband/backlash, then chased the target.
    The ramp covers 0.6 of peak-velocity * ramp-time; the mirrored
    deceleration ramp covers 0.4, giving a rapid but smooth stop.
    """
    u = max(0.0, min(1.0, u))
    return (0.5 * u * u + u ** 4 - 1.4 * u ** 5 + 0.5 * u ** 6)


# Peak derivative of the velocity ramp shape above.
_RAMP_PEAK_ACCEL_FACTOR = 1.512


def _scurve_ease(elapsed, duration, accel_time, decel_time):
    """Normalised position for an S-curve velocity trapezoid.

    Velocity rises smoothly, optionally cruises, then falls smoothly
    to rest. Unlike a whole-move sine/smootherstep, a long move spends
    most of its time at a useful cruise velocity instead of creeping
    at the ends and surging in the middle.
    """
    if elapsed <= 0:
        return 0.0
    if elapsed >= duration:
        return 1.0
    accel_time = max(0.0, min(float(accel_time), duration))
    decel_time = max(0.0, min(float(decel_time), duration - accel_time))
    cruise_time = duration - accel_time - decel_time
    # Area under the normalised velocity curve.
    area_factor = cruise_time + 0.6 * accel_time + 0.4 * decel_time
    peak = 1.0 / area_factor

    if accel_time > 0 and elapsed < accel_time:
        u = elapsed / accel_time
        return peak * accel_time * _velocity_ramp_integral(u)
    if elapsed < accel_time + cruise_time:
        return peak * (0.6 * accel_time + elapsed - accel_time)
    if decel_time <= 0:
        return 1.0
    u = (elapsed - accel_time - cruise_time) / decel_time
    return peak * (
        0.6 * accel_time + cruise_time + decel_time * (
            u - _velocity_ramp_integral(u)))


def motion_ease(profile, elapsed, duration, accel_time=0.0,
                decel_time=0.0):
    """Evaluate a named motion profile at `elapsed` seconds."""
    if duration <= 0:
        return 1.0
    profile = normalize_motion_profile(profile)
    if profile == "full":
        return 1.0 if elapsed > 0 else 0.0
    if profile == "smooth":
        return _scurve_ease(elapsed, duration, accel_time, decel_time)
    raise ValueError(
        f"Unknown motion profile: {profile}. "
        f"Choose one of: {', '.join(MOTION_PROFILES)}")


class Robot:
    def __init__(self, config_path="config.json", config=None, sim=False,
                 clock=time.monotonic, current_reader=None):
        self.config = validate_config(
            config if config is not None else load_config(config_path))
        # Simulation can come from the flag, the CLI --sim, or config.
        self.sim = bool(sim or self.config.get("simulation", {}).get("enabled"))

        grip_cfg = self.config.get("gripper", {})
        self.gripper_open = float(grip_cfg.get("open_angle", -58))
        self.gripper_loosely_closed = float(
            grip_cfg.get("loosely_closed_angle", 0))

        motion = self.config.get("motion", {})
        self.motion_profile = normalize_motion_profile(
            motion.get("profile", "smooth"))
        if self.motion_profile is None:
            raise ValueError(
                f"Unknown motion profile: {motion.get('profile')}. "
                f"Choose one of: {', '.join(MOTION_PROFILES)}")
        self.deg_per_s = float(motion.get("deg_per_s", 90))
        # Smooth is deliberately gentler than the first S-curve
        # prototype, which Caleb found barely distinguishable from raw.
        self.max_velocity = float(
            motion.get("max_velocity_deg_s", 150))
        self.max_acceleration = float(
            motion.get("max_acceleration_deg_s2", 750))
        self.max_deceleration = float(
            motion.get("max_deceleration_deg_s2", 650))
        # For the quintic velocity ramp, peak acceleration is
        # 1.512 * peak_velocity / ramp_time. Derive the default ramp
        # times from the configured limits unless overridden.
        self.accel_time = float(motion.get(
            "accel_time_s",
            _RAMP_PEAK_ACCEL_FACTOR * self.max_velocity
            / self.max_acceleration
            if self.max_acceleration > 0 else 0.302))
        self.decel_time = float(motion.get(
            "decel_time_s",
            _RAMP_PEAK_ACCEL_FACTOR * self.max_velocity
            / self.max_deceleration
            if self.max_deceleration > 0 else 0.349))
        self.min_duration = float(motion.get("min_duration_s", 0.28))
        self.max_duration = float(motion.get("max_duration_s", 2.5))
        self.step_s = float(motion.get("step_s", 0.02))
        # The gripper gets its own gentler pace: closing onto an object
        # and opening to release it should never use full arm speed.
        self.grasp_speed = float(motion.get("grasp_speed_deg_s", 35))
        self.gripper_open_speed = float(
            motion.get("gripper_open_speed_deg_s", 90))
        self._stop_requested = threading.Event()
        self.last_motion_stats = None

        # Software's believed position: the startup pose (REST, folded -
        # how the arm is parked), WITHOUT moving anything.
        startup_name = self.config.get("startup_pose", "rest")
        startup = self.config.get("poses", {}).get(startup_name, {})
        self.joints = {}
        for name, cfg in self.config["joints"].items():
            servo = create_servo(
                cfg["pin"],
                cfg.get("min_pw", 0.0005),
                cfg.get("max_pw", 0.0025),
                sim=self.sim,
            )
            self.joints[name] = Joint(
                name=name,
                gpio=cfg["pin"],
                servo=servo,
                safe_min_angle=cfg["min_angle"],
                safe_max_angle=cfg["max_angle"],
                initial_angle=startup.get(name, 0),
            )
        self.current_angles = {
            name: joint.angle for name, joint in self.joints.items()
        }
        self.poses = self.config.get("poses", {})

        self.safety = SafetySupervisor(
            self.config,
            clock=clock,
            on_warn=self._on_grip_warn,
            on_ease_off=self._on_grip_ease_off,
            on_current_backoff=self._on_current_backoff,
        )
        self.current_reader = (
            current_reader if current_reader is not None
            else INA219Reader(self.config)
        )
        self.holding_object = None

    # -- sleep helper: simulation never actually waits ------------------

    def _sleep(self, seconds):
        if not self.sim:
            time.sleep(seconds)

    # -- arm / disarm ----------------------------------------------------

    @property
    def armed(self):
        return self.safety.armed

    def _deliberate_duration(self, pose_name):
        """Slow, deliberate pace for wake/sleep/shutdown pose moves.

        On the first real run (2026-12-12) the shutdown fold swung the
        base around briskly. Rising to alert and folding to rest should
        read as deliberate, not snappy: ~40 deg/s on the largest joint
        delta, at least 1.2 s, at most 4 s. Explicit home/rest commands
        keep the normal motion speed.
        """
        targets = self.poses.get(pose_name, {})
        largest = max(
            (abs(float(a) - self.current_angles.get(n, 0.0))
             for n, a in targets.items()),
            default=0.0,
        )
        return max(1.2, min(4.0, largest / 40.0))

    def arm(self):
        """Wake: arm, then rise from REST to HOME (basic alert).

        The move to home IS the sign ARC is on (Caleb, 2026-12-12) -
        ramped, synchronised, and deliberately paced.
        """
        self.safety.arm()
        print("ARC armed - rising to home (basic alert).")
        self.go_to_pose("home", duration=self._deliberate_duration("home"))

    def sleep(self):
        """Return to REST (folded, as parked), then disarm."""
        if self.armed:
            try:
                self.go_to_pose(
                    "rest", duration=self._deliberate_duration("rest"))
            except MotionStoppedError:
                # A deliberate stop means hold position and stay armed;
                # do not quietly disarm halfway through the fold.
                raise
            except Exception as e:
                print(f"Could not reach rest pose ({e}); disarming anyway.")
        self.disarm()

    def disarm(self):
        self.safety.disarm()
        self.holding_object = None
        print("ARC disarmed.")

    # -- basic state -------------------------------------------------------

    def get_current_angles(self):
        return dict(self.current_angles)

    # -- motion ------------------------------------------------------------

    # -- cooperative stop --------------------------------------------------

    def request_stop(self):
        """Ask any running motion to hold position at the next tick."""
        self._stop_requested.set()

    def clear_stop(self):
        self._stop_requested.clear()

    @property
    def stop_requested(self):
        return self._stop_requested.is_set()

    def check_stop(self):
        if self.stop_requested:
            raise MotionStoppedError(
                "Motion stopped; ARC is holding its current position.")

    # -- motion tuning -----------------------------------------------------

    def set_motion_profile(self, profile):
        """Select Full (raw target) or Smooth (perfected S-curve)."""
        normalized = normalize_motion_profile(profile)
        if normalized is None:
            raise ValueError(
                f"Unknown motion profile: {profile}. "
                f"Choose one of: {', '.join(MOTION_PROFILES)}")
        self.motion_profile = normalized
        return self.motion_profile

    def set_motion_limits(self, max_velocity=None,
                          max_acceleration=None,
                          max_deceleration=None):
        """Tune S-curve limits at runtime without editing config."""
        updates = (
            ("max_velocity", max_velocity, 30, 360, "deg/s"),
            ("max_acceleration", max_acceleration, 100, 4000, "deg/s^2"),
            ("max_deceleration", max_deceleration, 100, 5000, "deg/s^2"),
        )
        for attr, value, lo, hi, unit in updates:
            if value is None:
                continue
            value = float(value)
            if not lo <= value <= hi:
                raise ValueError(
                    f"{attr} must be between {lo} and {hi} {unit}.")
            setattr(self, attr, value)
        self.accel_time = (
            _RAMP_PEAK_ACCEL_FACTOR * self.max_velocity
            / self.max_acceleration)
        self.decel_time = (
            _RAMP_PEAK_ACCEL_FACTOR * self.max_velocity
            / self.max_deceleration)
        return self.motion_report()

    def motion_report(self):
        report = (
            f"Motion profile: {self.motion_profile} "
            f"(max {self.max_velocity:.0f} deg/s, "
            f"accel {self.max_acceleration:.0f} deg/s^2, "
            f"decel {self.max_deceleration:.0f} deg/s^2, "
            f"update {self.step_s * 1000:.0f} ms)")
        stats = self.last_motion_stats
        if stats:
            report += (
                f"\nLast move: {stats['profile']}, "
                f"{stats['largest_delta_deg']:.0f} deg in "
                f"{stats['duration_s']:.2f} s, "
                f"{stats['samples']} samples, "
                f"max lateness {stats['max_lateness_ms']:.0f} ms"
                + (", stopped early" if stats.get("stopped") else ""))
        return report

    def _motion_plan(self, largest, duration=None, profile=None):
        """Return (duration, accel_time, decel_time) for a move.

        Smooth duration is derived from peak velocity and peak
        acceleration/deceleration limits. Short moves never reach
        cruise velocity; long moves accelerate, cruise, then stop.
        Full has no software trajectory. An explicit duration (wake,
        sleep, idle, gripper) always uses Smooth.
        """
        profile = normalize_motion_profile(profile or self.motion_profile)
        if profile is None:
            raise ValueError(
                f"Unknown motion profile: {profile}. "
                f"Choose one of: {', '.join(MOTION_PROFILES)}")

        if duration is not None:
            duration = max(0.01, float(duration))
            return (
                duration,
                min(self.accel_time, 0.45 * duration),
                min(self.decel_time, 0.45 * duration),
            )
        if profile == "full":
            return 0.0, 0.0, 0.0

        # Quintic velocity ramps:
        # ramp_time = 1.512 * Vp / Apeak. The accel ramp covers
        # 0.6*Vp*accel_time; the decel ramp covers 0.4*Vp*decel_time.
        accel_factor = _RAMP_PEAK_ACCEL_FACTOR / self.max_acceleration \
            if self.max_acceleration > 0 else 0.0
        decel_factor = _RAMP_PEAK_ACCEL_FACTOR / self.max_deceleration \
            if self.max_deceleration > 0 else 0.0
        ramp_factor = 0.6 * accel_factor + 0.4 * decel_factor
        if ramp_factor <= 0 or self.max_velocity <= 0:
            duration = largest / self.deg_per_s \
                if self.deg_per_s > 0 else 0.3
            duration = max(self.min_duration,
                           min(self.max_duration, duration))
            return duration, 0.45 * duration, 0.45 * duration

        # Peak velocity if the move is too short to cruise:
        # distance = Vp * (0.6*accel_time + 0.4*decel_time).
        triangular_peak = math.sqrt(largest / ramp_factor)
        if triangular_peak <= self.max_velocity:
            peak = triangular_peak
            accel_time = accel_factor * peak
            decel_time = decel_factor * peak
            duration = accel_time + decel_time
        else:
            peak = self.max_velocity
            accel_time = accel_factor * peak
            decel_time = decel_factor * peak
            ramp_distance = peak * (
                0.6 * accel_time + 0.4 * decel_time)
            cruise_time = max(0.0, largest - ramp_distance) / peak
            duration = accel_time + cruise_time + decel_time

        if duration < self.min_duration:
            duration = self.min_duration
            accel_time = min(accel_time, 0.45 * duration)
            decel_time = min(decel_time, 0.45 * duration)
        elif duration > self.max_duration:
            duration = self.max_duration
            accel_time = min(accel_time, 0.45 * duration)
            decel_time = min(decel_time, 0.45 * duration)
        return duration, accel_time, decel_time

    def move_all(self, targets, duration=None, quiet=False, profile=None):
        """
        Ramped, synchronised move: every joint in `targets` starts and
        arrives together, following the selected motion profile.
        Raises DisarmedError if disarmed, ValueError (before moving
        anything) if any target is outside its safe limits.
        """
        self.safety.require_armed()
        targets = {n: float(a) for n, a in targets.items()}
        for name, angle in targets.items():
            if name not in self.joints:
                raise ValueError(f"Unknown joint: {name}")
            self.joints[name].check(angle)  # validate ALL before moving

        starts = {n: self.current_angles[n] for n in targets}
        deltas = {n: targets[n] - starts[n] for n in targets}
        largest = max((abs(d) for d in deltas.values()), default=0.0)
        if largest < 1e-9:
            return
        profile = normalize_motion_profile(profile or self.motion_profile)
        if profile is None:
            raise ValueError(
                f"Unknown motion profile: {profile}. "
                f"Choose one of: {', '.join(MOTION_PROFILES)}")
        if duration is not None:
            # Deliberate/gentle moves stay Smooth even in Full mode.
            profile = "smooth"
        duration, accel_time, decel_time = self._motion_plan(
            largest, duration=duration, profile=profile)
        steps = max(1, int(math.ceil(duration / self.step_s))) \
            if self.step_s > 0 else 1
        stats = {
            "profile": profile,
            "largest_delta_deg": largest,
            "duration_s": duration,
            "samples": 0,
            "max_lateness_ms": 0.0,
            "stopped": False,
        }
        self.last_motion_stats = stats

        if profile == "full":
            # Full power: one target command per joint, straight to the
            # angle. The servo's internal controller supplies the effort
            # and natural slowdown as position error shrinks.
            self.check_stop()
            for name in targets:
                self.joints[name].set_angle(targets[name])
                self.current_angles[name] = targets[name]
            stats["samples"] = 1
            if not quiet:
                for name in targets:
                    print(f"{name} -> {targets[name]:.1f} deg")
            if self.current_angles.get("gripper", 0) \
                    <= self.gripper_open + 2:
                self.safety.end_hold()
                self.holding_object = None
            return

        # Establish the believed start pose first. On wake this is the
        # REST pose, so the first pulses hold ARC where it is parked
        # before the profile begins moving it.
        for name in targets:
            self.joints[name].set_angle(starts[name])
            self.current_angles[name] = starts[name]

        started = time.monotonic()
        try:
            for i in range(1, steps + 1):
                self.check_stop()
                scheduled = min(duration, i * self.step_s) \
                    if self.step_s > 0 else duration
                if self.sim:
                    # Simulation does not wait; use the scheduled sample
                    # so tests see the same trajectory shape as the arm.
                    elapsed = scheduled
                else:
                    # Sleep until an absolute deadline, not for a fixed
                    # interval after doing work. If Python or gpiozero
                    # is late, evaluate the profile at the actual
                    # elapsed time and skip stale intermediate targets.
                    remaining = started + scheduled - time.monotonic()
                    if remaining > 0:
                        self._sleep(remaining)
                    elapsed = min(duration, time.monotonic() - started)
                    stats["max_lateness_ms"] = max(
                        stats["max_lateness_ms"],
                        max(0.0, elapsed - scheduled) * 1000.0)
                self.check_stop()
                ease = motion_ease(
                    profile, elapsed, duration, accel_time, decel_time)
                for name in targets:
                    angle = starts[name] + deltas[name] * ease
                    self.joints[name].set_angle(angle)
                    self.current_angles[name] = angle
                stats["samples"] += 1
                if elapsed >= duration:
                    break
        except MotionStoppedError:
            stats["stopped"] = True
            raise

        # Land exactly on target (no float drift from the easing steps).
        for name in targets:
            self.joints[name].set_angle(targets[name])
            self.current_angles[name] = targets[name]
        if not quiet:
            for name in targets:
                print(f"{name} -> {targets[name]:.1f} deg")

        # A gripper opened wide ends any hold tracking.
        if self.current_angles.get("gripper", 0) <= self.gripper_open + 2:
            self.safety.end_hold()
            self.holding_object = None

    def move_joint(self, name, angle, duration=None):
        self.move_all({name: angle}, duration=duration)

    def go_to_pose(self, name, duration=None):
        if name not in self.poses:
            print(f"Unknown pose: {name}")
            return False
        targets = dict(self.poses[name])
        if self.holding_object is not None and "gripper" in targets:
            # Never let a pose change the grip on a held object.
            del targets["gripper"]
        print(f"Going to pose: {name}")
        self.move_all(targets, duration=duration)
        return True

    def home(self):
        return self.go_to_pose("home")

    def rest(self):
        return self.go_to_pose("rest")

    # -- gripper -----------------------------------------------------------

    def grasp(self, object_name):
        """
        Close the gripper onto a known object with a gentle S-curve,
        stopping at that object's grasp_angle from config. Never commands past
        the angle, and never past loosely-closed (0 deg) at all.
        Returns the final gripper angle.
        """
        self.safety.require_armed()
        objects = self.config.get("objects", {})
        if object_name not in objects:
            raise ValueError(
                f"Unknown object '{object_name}'. Known: "
                f"{', '.join(sorted(objects)) or '(none in config)'}"
            )
        target = float(objects[object_name]["grasp_angle"])
        if target > self.gripper_loosely_closed:
            raise ValueError(
                f"Refusing to grasp '{object_name}': grasp_angle {target} "
                f"is past loosely-closed ({self.gripper_loosely_closed}). "
                f"That is how the original gripper servo burnt out - "
                f"fix the config, do not squeeze harder."
            )
        self.joints["gripper"].check(target)

        current = self.current_angles["gripper"]
        distance = abs(target - current)
        duration = max(
            0.4, min(1.5, distance / self.grasp_speed
                     if self.grasp_speed > 0 else 0.8))
        self.move_all(
            {"gripper": target}, duration=duration,
            quiet=True, profile="smooth")
        angle = self.current_angles["gripper"]

        self.holding_object = object_name
        self.safety.start_hold(object_name)
        note = "" if objects[object_name].get("calibrated") \
            else "  (placeholder angle - TO CALIBRATE)"
        print(f"Grasped '{object_name}' at {angle:.1f} deg{note}")
        return angle

    def open_gripper(self):
        """The only gripper 'preset': fully open. Also ends hold tracking."""
        distance = abs(
            self.gripper_open - self.current_angles["gripper"])
        duration = max(
            0.3, min(0.8, distance / self.gripper_open_speed
                     if self.gripper_open_speed > 0 else 0.6))
        self.move_all(
            {"gripper": self.gripper_open}, duration=duration,
            profile="smooth")
        self.safety.end_hold()
        self.holding_object = None

    def release(self):
        """Release whatever is held (open at the current position)."""
        self.open_gripper()
        print("Released.")

    # -- safety callbacks / periodic check ---------------------------------

    def _on_grip_warn(self, elapsed):
        print(f"WARNING: gripper has been holding "
              f"'{self.holding_object}' for {elapsed:.0f}s. "
              f"It will ease off at {self.safety.release_s:.0f}s.")

    def _ease_gripper(self, degrees, why):
        """Immediate small opening move (bypasses the ramp on purpose:
        this is a protective reaction, it should happen now)."""
        target = max(self.gripper_open,
                     self.current_angles["gripper"] - abs(degrees))
        self.joints["gripper"].set_angle(target)
        self.current_angles["gripper"] = target
        print(f"Gripper eased off ({why}) -> {target:.1f} deg")

    @property
    def grip_eased(self):
        return self.safety.grip_eased

    def _on_grip_ease_off(self, degrees):
        self._ease_gripper(degrees, "hold timeout")
        # Still holding, just more gently: do not forget the object.

    def _on_current_backoff(self, degrees, current_ma):
        self._ease_gripper(
            degrees, f"current {current_ma:.0f} mA over threshold")
        # Note: the hold itself continues, on a gentler grip - the
        # supervisor restarted the hold clock when it called us.

    def check_safety(self, now=None):
        """
        One safety pass: grip hold timeout + (optional) current check.
        The main loop calls this after every command; tests call it
        directly with a fake clock. Returns the supervisor's verdict
        ("warn" / "ease_off" / "current_backoff" / None).
        """
        verdict = self.safety.check(now=now)
        if verdict is not None:
            return verdict
        if self.current_reader is not None:
            reading = self.current_reader.read_current_ma()
            return self.safety.check_current(reading)
        return None

    # -- shutdown ------------------------------------------------------------

    def detach_all(self):
        for joint in self.joints.values():
            joint.detach()
        print("All servos detached.")

    def shutdown(self):
        """Rest (if armed) then detach, as the GPT version did on quit."""
        if self.armed:
            try:
                self.go_to_pose(
                    "rest", duration=self._deliberate_duration("rest"))
            except Exception as e:
                print(f"Could not reach rest pose ({e}); detaching anyway.")
            self._sleep(0.5)
        self.detach_all()
        self.disarm()
        print("ARC shutdown complete.")

    # -- status ----------------------------------------------------------------

    def status(self):
        hold = ""
        if self.holding_object is not None:
            eased = ", eased" if self.grip_eased else ""
            hold = f" ({self.safety.hold_seconds():.0f}s{eased})"
        lines = ["", "ARC Status", "----------",
                 f"armed: {self.armed}   holding: "
                 f"{self.holding_object}{hold}   "
                 f"motion: {self.motion_profile}"]
        for name in JOINT_ORDER:
            joint = self.joints.get(name)
            if joint is None:
                continue
            lines.append(
                f"{name:<12} GPIO {joint.gpio:<3} "
                f"{self.current_angles[name]:>6.1f} deg"
            )
        return "\n".join(lines)
