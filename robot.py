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

- Motion is ramped and synchronised: all joints in a move follow the
  same smootherstep easing over one shared duration (based on the
  largest joint delta), updating in small steps. No jump-to-angle
  moves anywhere in the main path - that was ARC_Grok's main motion
  defect and a source of inrush current and mechanical shock.

- The gripper is a DS3225: -58 = fully open, 0 = ALREADY loosely
  closed. grasp(object) closes in small steps to that object's own
  grasp_angle from config - and refuses any grasp angle above the
  loosely-closed angle. There is no hard "close" preset; ARC_Grok's
  close=20 is the burnout mechanism this repo exists to remove.
"""

import json
import math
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


def _smootherstep(t):
    """Easing profile: zero velocity AND zero acceleration at both ends."""
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6 - 15) + 10)


class Robot:
    def __init__(self, config_path="config.json", config=None, sim=False,
                 clock=time.monotonic, current_reader=None):
        self.config = config if config is not None else load_config(config_path)
        # Simulation can come from the flag, the CLI --sim, or config.
        self.sim = bool(sim or self.config.get("simulation", {}).get("enabled"))

        grip_cfg = self.config.get("gripper", {})
        self.gripper_open = float(grip_cfg.get("open_angle", -58))
        self.gripper_loosely_closed = float(
            grip_cfg.get("loosely_closed_angle", 0))

        motion = self.config.get("motion", {})
        self.deg_per_s = float(motion.get("deg_per_s", 90))
        self.min_duration = float(motion.get("min_duration_s", 0.3))
        self.max_duration = float(motion.get("max_duration_s", 2.5))
        self.step_s = float(motion.get("step_s", 0.02))
        self.grasp_step_deg = float(motion.get("grasp_step_deg", 4))
        self.grasp_step_pause = float(motion.get("grasp_step_pause_s", 0.05))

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

    def move_all(self, targets, duration=None, quiet=False):
        """
        Ramped, synchronised move: every joint in `targets` starts and
        arrives together, eased with a smootherstep profile.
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
        if duration is None:
            duration = largest / self.deg_per_s if self.deg_per_s > 0 else 0.3
            duration = max(self.min_duration,
                           min(self.max_duration, duration))
        steps = max(1, int(math.ceil(duration / self.step_s))) \
            if self.step_s > 0 else 1

        for i in range(1, steps + 1):
            ease = _smootherstep(i / steps)
            for name in targets:
                angle = starts[name] + deltas[name] * ease
                self.joints[name].set_angle(angle)
                self.current_angles[name] = angle
            if i < steps:
                self._sleep(self.step_s)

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
        Close the gripper onto a known object, in small steps, stopping
        at that object's grasp_angle from config. Never commands past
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
        step = self.grasp_step_deg if target > current else -self.grasp_step_deg
        angle = current
        while (step > 0 and angle < target) or (step < 0 and angle > target):
            angle = min(angle + step, target) if step > 0 \
                else max(angle + step, target)
            self.joints["gripper"].set_angle(angle)
            self.current_angles["gripper"] = angle
            self._sleep(self.grasp_step_pause)

        self.holding_object = object_name
        self.safety.start_hold(object_name)
        note = "" if objects[object_name].get("calibrated") \
            else "  (placeholder angle - TO CALIBRATE)"
        print(f"Grasped '{object_name}' at {angle:.1f} deg{note}")
        return angle

    def open_gripper(self):
        """The only gripper 'preset': fully open. Also ends hold tracking."""
        self.move_all({"gripper": self.gripper_open})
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

    def _on_grip_ease_off(self, degrees):
        self._ease_gripper(degrees, "hold timeout")
        self.holding_object = None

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
        lines = ["", "ARC Status", "----------",
                 f"armed: {self.armed}   holding: {self.holding_object}"]
        for name in JOINT_ORDER:
            joint = self.joints.get(name)
            if joint is None:
                continue
            lines.append(
                f"{name:<12} GPIO {joint.gpio:<3} "
                f"{self.current_angles[name]:>6.1f} deg"
            )
        return "\n".join(lines)
