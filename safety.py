"""
Safety supervisor for ARC.

Two jobs, both new relative to ARC_Grok / ARC (neither had either):

1. Arm / disarm. The robot starts DISARMED and does not move - not
   even to home - until an explicit wake/arm. Every motion entry point
   in Robot calls require_armed() first. (The GPT repo's Robot()
   auto-homed in its constructor; that is exactly what this prevents.)

2. Gripper hold monitoring - the direct lesson of 2026-10-16, when the
   original MG996R gripper servo held a pen in a static stall,
   overheated, smoked and died. While the gripper is continuously
   closed on something:
     - at grip_warn_s    (default 45 s): warn (buzzer + callback)
     - at grip_release_s (default 60 s): ease the gripper off
   The 60 s release is a BACKUP FUSE, not the force limit - the primary
   protection is per-object grasp angles (robot.grasp never commands
   past an object's recorded contact angle).

check() is deliberately a plain method the main loop (and the tests)
can call - it does not depend on a background thread existing. A
thread *may* also call it, but correctness never relies on one.

The clock is injectable (clock=...) so tests can drive the timeouts
with a fake clock instead of waiting a minute.
"""

import time


class DisarmedError(RuntimeError):
    """Raised when a motion is commanded while ARC is disarmed."""


class SafetySupervisor:
    def __init__(self, config, clock=time.monotonic,
                 on_warn=None, on_ease_off=None, on_current_backoff=None):
        safety = config.get("safety", {})
        self.warn_s = float(safety.get("grip_warn_s", 45))
        self.release_s = float(safety.get("grip_release_s", 60))
        self.ease_off_deg = float(safety.get("grip_ease_off_deg", 5))
        self.backoff_deg = float(safety.get("grip_backoff_deg", 3))
        sensor_cfg = safety.get("current_sensor", {}) or {}
        self.current_threshold_ma = float(sensor_cfg.get("threshold_ma", 800))

        self._clock = clock
        self._on_warn = on_warn
        self._on_ease_off = on_ease_off
        self._on_current_backoff = on_current_backoff

        self.armed = False
        self._grip_since = None      # clock time the current grip began
        self._grip_object = None
        self._grip_eased = False
        self._warned = False

    # -- arm / disarm -------------------------------------------------

    def arm(self):
        self.armed = True

    def disarm(self):
        self.armed = False
        self.end_hold()

    def require_armed(self):
        if not self.armed:
            raise DisarmedError(
                "ARC is disarmed - no motion until 'wake' (arm). "
                "This is deliberate: ARC never moves on startup."
            )

    # -- grip hold tracking -------------------------------------------

    @property
    def holding(self):
        return self._grip_since is not None

    @property
    def holding_object(self):
        return self._grip_object

    @property
    def grip_eased(self):
        return self._grip_eased

    def hold_seconds(self, now=None):
        if self._grip_since is None:
            return 0.0
        return (self._clock() if now is None else now) - self._grip_since

    def start_hold(self, object_name=None):
        self._grip_since = self._clock()
        self._grip_object = object_name
        self._grip_eased = False
        self._warned = False

    def end_hold(self):
        self._grip_since = None
        self._grip_object = None
        self._grip_eased = False
        self._warned = False

    # -- periodic check (call from the main loop) ----------------------

    def check(self, now=None):
        """
        Run one monitoring pass. Returns None, "warn", "ease_off" or
        "current_backoff" (current is handled by check_current()).
        """
        if self._grip_since is None:
            return None
        now = self._clock() if now is None else now
        elapsed = now - self._grip_since
        if elapsed >= self.release_s:
            # Easing off is not releasing: ARC may still be holding the
            # object, just more gently. Keep the object tracked, mark
            # the grip eased, and restart the clock so the next safety
            # interval is measured from the gentler grip.
            self._grip_since = now
            self._grip_eased = True
            self._warned = False
            if self._on_ease_off is not None:
                self._on_ease_off(self.ease_off_deg)
            return "ease_off"
        if elapsed >= self.warn_s and not self._warned:
            self._warned = True
            if self._on_warn is not None:
                self._on_warn(elapsed)
            return "warn"
        return None

    def check_current(self, current_ma):
        """
        Feed one current-sensor reading (mA, or None for no sensor).
        Over threshold while holding = the gripper is straining into a
        stall: back off a few degrees and restart the hold clock (the
        back-off is the response; the 60 s fuse still applies from the
        new, gentler grip).
        Returns "current_backoff" or None.
        """
        if current_ma is None or self._grip_since is None:
            return None
        if float(current_ma) <= self.current_threshold_ma:
            return None
        if self._on_current_backoff is not None:
            self._on_current_backoff(self.backoff_deg, float(current_ma))
        self._grip_since = self._clock()
        self._grip_eased = True
        self._warned = False
        return "current_backoff"
