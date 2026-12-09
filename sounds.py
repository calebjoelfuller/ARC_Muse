"""
Buzzer sounds for ARC - simplified from ARC_Grok's version.

ARC_Grok drove the passive piezo with pigpio waves because pigpio's
fixed PWM frequencies mangle melodies. That engine worked but was the
single most complicated module in the repo for the least critical
feature. ARC_Muse uses gpiozero's TonalBuzzer instead: shorter, and
the tunes (ack/happy/sad/warn/rest + the personality set in config)
still read clearly as beeps even if pitch accuracy is not perfect.

Volume: TonalBuzzer has no real volume control on a piezo, so
set_volume() only stores the value (ARC_Grok's pulse-density trick is
dropped - noted here so nobody goes looking for it).

In simulation mode, or if the buzzer/GPIO cannot be opened for any
reason, the buzzer disables itself quietly and every method is a
no-op. Sound must never be able to stop the arm working.
"""

import math
import time

DEFAULT_TUNES = {
    "ack": [{"freq": 880, "ms": 40}, {"freq": 1320, "ms": 50}],
    "happy": [
        {"sweep": [500, 1500], "steps": 10, "ms": 160},
        {"freq": 1700, "ms": 50},
    ],
    "sad": [{"sweep": [800, 220], "steps": 8, "ms": 200}],
    "warn": [
        {"freq": 350, "ms": 70},
        {"silence": 40},
        {"freq": 350, "ms": 70},
    ],
    "rest": [{"sweep": [1000, 280], "steps": 8, "ms": 180}],
}

VOLUME_WORDS = {"off": 0.0, "quiet": 0.15, "normal": None, "loud": 0.65}


def _freq_to_midi(freq):
    return 69 + 12 * math.log2(float(freq) / 440.0)


class ArcBuzzer:
    def __init__(self, config, sim=False):
        cfg = config.get("buzzer", {}) or {}
        self.pin = int(cfg.get("pin", 25))
        self.tunes = cfg.get("tunes") or DEFAULT_TUNES
        try:
            vol = float(cfg.get("volume", 0.35))
        except (TypeError, ValueError):
            vol = 0.35
        self.default_volume = max(0.0, min(1.0, vol))
        self.volume = self.default_volume
        self.enabled = False
        self._buzzer = None

        if sim or not cfg.get("enabled", False):
            return
        try:
            from gpiozero import TonalBuzzer
            from gpiozero.pins.pigpio import PiGPIOFactory

            self._buzzer = TonalBuzzer(self.pin, pin_factory=PiGPIOFactory())
            self.enabled = True
        except Exception as e:
            print(f"Buzzer unavailable ({e}); running silent.")
            self._buzzer = None
            self.enabled = False

    # -- volume (stored only - see module docstring) -------------------

    def set_volume(self, volume):
        self.volume = max(0.0, min(1.0, float(volume)))
        return self.volume

    def nudge_volume(self, delta):
        return self.set_volume(self.volume + delta)

    def volume_word(self, word):
        word = (word or "").strip().lower()
        if word not in VOLUME_WORDS:
            print("Volume: off, quiet, normal, loud, or a number 0..1")
            return None
        target = VOLUME_WORDS[word]
        if target is None:
            target = self.default_volume
        return self.set_volume(target)

    # -- playing --------------------------------------------------------

    def _tone(self, freq, seconds):
        if not self.enabled or self._buzzer is None:
            time.sleep(seconds)
            return
        try:
            self._buzzer.play(_freq_to_midi(freq))
            time.sleep(seconds)
            self._buzzer.stop()
        except Exception:
            time.sleep(seconds)

    def play(self, name):
        tune = self.tunes.get(name)
        if not tune:
            return
        for note in tune:
            ms = float(note.get("ms", 60))
            if "silence" in note:
                time.sleep(float(note["silence"]) / 1000.0)
            elif "sweep" in note:
                start, end = note["sweep"]
                steps = max(1, int(note.get("steps", 8)))
                per = (ms / 1000.0) / steps
                for i in range(steps + 1):
                    freq = start + (end - start) * i / steps
                    self._tone(freq, per)
            elif "freq" in note:
                self._tone(float(note["freq"]), ms / 1000.0)

    def ack(self):
        self.play("ack")

    def happy(self):
        self.play("happy")

    def sad(self):
        self.play("sad")

    def warn(self):
        self.play("warn")

    def rest(self):
        self.play("rest")

    def close(self):
        if self._buzzer is not None:
            try:
                self._buzzer.stop()
                self._buzzer.close()
            except Exception:
                pass
            self._buzzer = None
        self.enabled = False
