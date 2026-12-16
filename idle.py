"""
Lively idle personality for ARC.

Work mode stays silent and still. Lively mode may show small signs of
life, but only inside strict guardrails:

- never arms or wakes ARC;
- only while already armed, empty-handed and parked near HOME;
- never in Off/Work/Alive or Focus;
- small wrist/base movements only, always restoring the exact pose;
- escalates slowly with inactivity, then asks a bored question.

The engine is deliberately separate from the CLI loop and accepts an
injectable clock, so the hour-long boredom path is unit-testable.
"""

import random
import threading
import time


class IdlePersonality:
    """Escalating idle behaviour for personality lively."""

    def __init__(self, robot, feedback, config=None, clock=None,
                 rng=None, sleeper=None):
        self.robot = robot
        self.feedback = feedback
        cfg = ((config or {}).get("personality", {}) or {}).get(
            "idle", {}) or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.first_after_s = float(cfg.get("first_after_s", 300))
        self.curious_after_s = float(cfg.get("curious_after_s", 900))
        self.bored_after_s = float(cfg.get("bored_after_s", 1800))
        self.bored_repeat_s = float(cfg.get("bored_repeat_s", 1800))
        self.check_interval_s = float(cfg.get("check_interval_s", 5))
        self.home_tolerance_deg = float(
            cfg.get("home_tolerance_deg", 8))
        self.clock = clock or time.monotonic
        self.rng = rng or random.Random()
        self.sleeper = sleeper or self._default_sleeper
        self.last_activity = self.clock()
        self.last_idle_at = None
        self.stage = 0
        self.last_direction = 0
        self._stop = threading.Event()
        self._thread = None
        self.lock = threading.RLock()

    def _default_sleeper(self, seconds):
        if not getattr(self.robot, "sim", False):
            time.sleep(seconds)

    # -- activity / eligibility -------------------------------------------

    def note_activity(self, now=None):
        """Reset boredom after any real interaction."""
        self.last_activity = self.clock() if now is None else now
        self.stage = 0

    def _near_home(self):
        home = (self.robot.poses or {}).get("home") or {}
        angles = self.robot.get_current_angles()
        for joint, target in home.items():
            if joint == "gripper":
                continue
            if abs(angles.get(joint, 0) - float(target)) > (
                    self.home_tolerance_deg):
                return False
        return True

    def eligible(self):
        return (
            self.enabled
            and self.feedback is not None
            and self.feedback.mode == "lively"
            and not self.feedback.focused
            and self.robot.armed
            and not getattr(self.robot, "stop_requested", False)
            and self.robot.holding_object is None
            and self._near_home()
        )

    def report(self, now=None):
        now = self.clock() if now is None else now
        idle_for = max(0.0, now - self.last_activity)
        state = "eligible" if self.eligible() else "inhibited"
        return (
            f"Lively idle: {state}, stage {self.stage}, "
            f"inactive {idle_for / 60:.1f} min "
            f"(glance {self.first_after_s / 60:.0f}m, "
            f"curious {self.curious_after_s / 60:.0f}m, "
            f"bored {self.bored_after_s / 60:.0f}m)"
        )

    # -- behaviour ----------------------------------------------------------

    def _direction(self):
        direction = self.rng.choice([-1, 1])
        if direction == self.last_direction:
            direction = -direction
        self.last_direction = direction
        return direction

    def _move(self, saved, offsets, duration=0.8):
        targets = {
            joint: saved.get(joint, 0) + delta
            for joint, delta in offsets.items()
        }
        self.robot.move_all(targets, duration=duration, quiet=True)

    def perform(self, stage, now=None, force=False):
        """Perform one idle stage if guardrails allow it."""
        if stage not in (1, 2, 3):
            raise ValueError("Idle stage must be 1, 2 or 3")
        if not self.eligible():
            return False

        now = self.clock() if now is None else now
        saved = self.robot.get_current_angles()
        direction = self._direction()
        try:
            if stage == 1:
                print("\n[personality] ARC glances around.")
                self.feedback.event("curious")
                self._move(saved, {
                    "wrist_roll": 18 * direction,
                    "wrist_pitch": 6,
                })
                self.sleeper(0.35)
            elif stage == 2:
                print("\n[personality] ARC is getting curious.")
                self.feedback.event("curious")
                self._move(saved, {
                    "base": 10 * direction,
                    "wrist_roll": -25 * direction,
                    "wrist_pitch": 10,
                }, duration=1.0)
                self.sleeper(0.5)
                self._move(saved, {
                    "base": -6 * direction,
                    "wrist_roll": 18 * direction,
                    "wrist_pitch": 4,
                }, duration=0.8)
                self.sleeper(0.35)
            else:
                print("\n[personality] ARC is bored and questioning you.")
                # A little Dum-E droop, then perk up and ask.
                self._move(saved, {
                    "shoulder": -4,
                    "elbow": 4,
                    "wrist_pitch": -8,
                    "wrist_roll": 12 * direction,
                }, duration=1.0)
                self.sleeper(0.45)
                self._move(saved, {
                    "wrist_pitch": 14,
                    "wrist_roll": 30 * direction,
                }, duration=0.8)
                self.feedback.event("bored")
                self.sleeper(0.8)
        finally:
            # Always return to the exact parked pose, provided ARC is
            # still armed and has not picked anything up meanwhile.
            if self.robot.armed and self.robot.holding_object is None:
                self.robot.move_all(saved, duration=0.8, quiet=True)

        self.stage = stage
        self.last_idle_at = now
        return True

    def tick(self, now=None):
        """Check inactivity and perform the next stage if due."""
        now = self.clock() if now is None else now
        if not self.eligible():
            return None
        idle_for = now - self.last_activity
        if idle_for >= self.bored_after_s:
            desired = 3
        elif idle_for >= self.curious_after_s:
            desired = 2
        elif idle_for >= self.first_after_s:
            desired = 1
        else:
            return None

        if desired < self.stage:
            return None
        if desired == self.stage:
            # Only the bored question repeats, and only after a long
            # polite interval. Earlier stages happen once per idle run.
            if desired != 3 or self.last_idle_at is None:
                return None
            if now - self.last_idle_at < self.bored_repeat_s:
                return None

        return desired if self.perform(desired, now=now) else None

    # -- background thread ----------------------------------------------------

    def start(self, lock=None):
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(lock,), daemon=True,
            name="arc-lively-idle")
        self._thread.start()
        return self._thread

    def _run(self, lock=None):
        while not self._stop.wait(self.check_interval_s):
            try:
                if lock is None:
                    self.tick()
                else:
                    with lock:
                        self.tick()
            except Exception as e:
                # Personality must never take down control. Report and
                # back off by treating this as activity.
                print(f"\n[personality] Idle behaviour paused: {e}")
                self.note_activity()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
