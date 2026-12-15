"""
Personality feedback events for ARC.

The rest of ARC_Muse should say what happened ("understood", "done",
"unsure", "refused") rather than naming a beep. This layer decides
whether that event is audible in the current personality mode and maps
it to the piezo buzzer's earcon grammar.

Modes:
  off    no routine personality feedback; safety feedback still sounds
  work   deterministic acknowledgement/status earcons, no idle behaviour
  alive  Work feedback for now; no autonomous idle behaviour yet
  lively R2-style prosody plus guarded idle signs of life

Speech is deliberately not implemented here. If a speaker is added,
selected events can gain a spoken backend without changing callers.
"""

MODES = ("off", "work", "alive", "lively")

# These remain audible in Off/Focus because they report safety state,
# not personality. The buzzer's own mute/volume still applies.
SAFETY_EVENTS = {"fault", "holding_reminder", "stopped"}

# Event name -> tune name in config.json / sounds.DEFAULT_TUNES.
EVENT_TUNES = {
    "ready": "ready",
    "heard": "heard",
    "understood": "understood",
    "done": "done",
    "unsure": "unsure",
    "confirm": "confirm",
    "cancelled": "cancelled",
    "refused": "refused",
    "fault": "fault",
    "stopped": "stopped",
    "holding_reminder": "holding_reminder",
    "curious": "curious",
    "bored": "question",
    "wake": "wake",
    "sleep": "rest",
}

# Lively keeps the semantic skeleton and changes only the delivery.
LIVELY_EVENT_TUNES = {
    "ready": "r2_ready",
    "heard": "r2_heard",
    "understood": "r2_understood",
    "done": "r2_done",
    "unsure": "r2_unsure",
    "confirm": "r2_confirm",
    "cancelled": "r2_cancelled",
    "refused": "r2_refused",
    "fault": "r2_fault",
    "stopped": "r2_stopped",
    "holding_reminder": "r2_holding",
    "curious": "r2_curious",
    "bored": "r2_unsure",
    "wake": "r2_wake",
    "sleep": "r2_sleep",
}


class Feedback:
    """Mode-aware feedback dispatcher wrapping an ArcBuzzer."""

    def __init__(self, sound, config=None):
        self.sound = sound
        cfg = (config or {}).get("personality", {}) or {}
        mode = str(cfg.get("default_mode", "work")).lower()
        self.mode = mode if mode in MODES else "work"
        self.focused = False
        self.log = []

    @property
    def effective_mode(self):
        return "off" if self.focused else self.mode

    def set_mode(self, mode):
        mode = str(mode or "").lower()
        if mode not in MODES:
            raise ValueError(
                f"Unknown personality mode '{mode}'. "
                f"Use one of: {', '.join(MODES)}")
        self.mode = mode
        self.focused = False
        return self.mode

    def set_focus(self, focused=True):
        self.focused = bool(focused)
        return self.focused

    def report(self):
        focus = " (focus override)" if self.focused else ""
        return f"Personality mode: {self.mode}{focus}"

    def event(self, name, force=False):
        """Emit a feedback event if the current mode allows it.

        Returns True if a tune was dispatched to the buzzer. In
        simulation the buzzer records the tune without making sound.
        """
        if name not in EVENT_TUNES:
            raise ValueError(f"Unknown feedback event '{name}'")
        if self.sound is None:
            self.log.append((name, False))
            return False
        if (not force and self.effective_mode == "off"
                and name not in SAFETY_EVENTS):
            self.log.append((name, False))
            return False

        if self.mode == "lively":
            tune = LIVELY_EVENT_TUNES[name]
        else:
            tune = EVENT_TUNES[name]
        played = self.sound.play(tune)
        dispatched = played is not False
        self.log.append((name, dispatched))
        return dispatched
