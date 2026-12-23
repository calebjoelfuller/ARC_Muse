"""
Buzzer sounds for ARC - passive piezo on one GPIO, transistor driven.

Tunes live in config.json under buzzer.tunes. Volume 0.0..1.0 in config
(and via the `volume` / `sound` commands) is perceived loudness.

Engine: pigpio *waves* with pulse-density volume, ported back from
ARC_Grok (2026-12-13, after Caleb found the volume control did nothing
on the first real run). Why not gpiozero TonalBuzzer / plain PWM:

- pigpio software PWM only supports ~18 fixed frequencies, so musical
  notes collapse onto those steps and melodies sound wrong. Waves give
  each note its true Hz.
- Volume cannot be a simple duty cycle on a piezo + transistor: every
  cycle still slams full voltage, so 0.1 and 1.0 sound almost the same.
  Pulse density instead: volume 1.0 is a full square wave; 0.1 is a
  sparse train of short pulses at that pitch. Density = volume squared
  (perceived loudness is roughly logarithmic).

An earlier ARC_Muse simplification used TonalBuzzer and stored the
volume value without applying it - always max volume. That was a
regression from the Grok version, which worked; this restores it.

In simulation mode, or if pigpio/the daemon cannot be reached, the
buzzer disables itself quietly and every method is a no-op. Sound must
never be able to stop the arm working.
"""

import time

DEFAULT_TUNES = {
    # Work-mode earcon grammar (2026-12-14). Config tunes override
    # these by name; missing names fall back to these defaults so an
    # older config still gains the semantic feedback vocabulary.
    "ready": [{"freq": 740, "ms": 45}],
    "heard": [{"freq": 988, "ms": 35}],
    "understood": [{"freq": 784, "ms": 45}, {"freq": 1047, "ms": 65}],
    "done": [
        {"freq": 1047, "ms": 40},
        {"freq": 1319, "ms": 40},
        {"freq": 1568, "ms": 75},
    ],
    "unsure": [
        {"freq": 740, "ms": 55},
        {"silence": 35},
        {"freq": 587, "ms": 55},
        {"silence": 35},
        {"freq": 740, "ms": 85},
    ],
    "confirm": [
        {"freq": 523, "ms": 70},
        {"silence": 55},
        {"freq": 784, "ms": 70},
        {"silence": 55},
        {"freq": 523, "ms": 90},
    ],
    "cancelled": [{"freq": 784, "ms": 55}, {"freq": 587, "ms": 90}],
    "refused": [
        {"freq": 440, "ms": 70},
        {"silence": 35},
        {"freq": 330, "ms": 115},
    ],
    "fault": [
        {"freq": 330, "ms": 65},
        {"silence": 45},
        {"freq": 330, "ms": 65},
        {"silence": 45},
        {"freq": 330, "ms": 65},
    ],
    "stopped": [{"freq": 1175, "ms": 35}, {"freq": 784, "ms": 75}],
    "holding_reminder": [
        {"freq": 740, "ms": 45},
        {"silence": 180},
        {"freq": 740, "ms": 45},
    ],
    "wake": [
        {"sweep": [523, 1047], "steps": 8, "ms": 240},
        {"freq": 1319, "ms": 60},
    ],
    # R2-style Lively variants: same meanings as Work, more prosody.
    "r2_ready": [{"sweep": [988, 1319], "steps": 6, "ms": 70}],
    "r2_heard": [{"sweep": [1319, 1568], "steps": 5, "ms": 45}],
    "r2_understood": [
        {"sweep": [880, 1320], "steps": 8, "ms": 45},
        {"silence": 25},
        {"sweep": [1568, 1319], "steps": 6, "ms": 55},
    ],
    "r2_done": [
        {"sweep": [784, 1047], "steps": 6, "ms": 45},
        {"sweep": [1047, 1319], "steps": 6, "ms": 45},
        {"freq": 1568, "ms": 70},
        {"sweep": [2093, 1760], "steps": 5, "ms": 45},
    ],
    "r2_unsure": [
        {"sweep": [659, 880], "steps": 8, "ms": 70},
        {"silence": 35},
        {"sweep": [740, 587], "steps": 7, "ms": 65},
        {"silence": 35},
        {"sweep": [880, 1175], "steps": 9, "ms": 95},
    ],
    "r2_confirm": [
        {"sweep": [784, 1047], "steps": 8, "ms": 70},
        {"silence": 45},
        {"sweep": [1047, 784], "steps": 8, "ms": 70},
        {"silence": 45},
        {"sweep": [784, 1175], "steps": 9, "ms": 85},
    ],
    "r2_cancelled": [
        {"sweep": [1047, 784], "steps": 8, "ms": 80},
        {"sweep": [784, 587], "steps": 10, "ms": 110},
    ],
    "r2_refused": [
        {"sweep": [392, 330], "steps": 7, "ms": 70},
        {"silence": 30},
        {"sweep": [330, 262], "steps": 7, "ms": 70},
        {"silence": 30},
        {"sweep": [262, 196], "steps": 10, "ms": 110},
    ],
    "r2_fault": [
        {"freq": 330, "ms": 55},
        {"silence": 35},
        {"freq": 330, "ms": 55},
        {"silence": 35},
        {"freq": 440, "ms": 55},
        {"silence": 35},
        {"freq": 330, "ms": 110},
    ],
    "r2_stopped": [{"sweep": [1568, 784], "steps": 9, "ms": 90}],
    "r2_holding": [
        {"freq": 1175, "ms": 40},
        {"silence": 90},
        {"freq": 1175, "ms": 40},
        {"silence": 160},
        {"sweep": [1319, 1175], "steps": 6, "ms": 55},
    ],
    "r2_wake": [
        {"sweep": [523, 1047], "steps": 9, "ms": 90},
        {"silence": 35},
        {"freq": 1319, "ms": 55},
        {"freq": 1568, "ms": 55},
        {"sweep": [2093, 1568], "steps": 9, "ms": 90},
    ],
    "r2_sleep": [
        {"sweep": [1047, 784], "steps": 12, "ms": 160},
        {"silence": 60},
        {"sweep": [659, 392], "steps": 14, "ms": 220},
        {"silence": 80},
        {"sweep": [330, 262], "steps": 10, "ms": 120},
    ],
    "r2_curious": [
        {"freq": 988, "ms": 45},
        {"silence": 45},
        {"sweep": [740, 988], "steps": 6, "ms": 55},
        {"silence": 70},
        {"sweep": [1175, 880], "steps": 7, "ms": 65},
    ],
    # Full two-bar riff cycle at 92 BPM, monophonic piezo version.
    # Chord groups are two sixteenth hits into a longer hit (.._),
    # cut slightly short: E, D-D-D---, A-A-A---, then the fill
    # G-E-D-B-A(bend/release)-G.
    "back_in_black_riff": [
        {"freq": 330, "ms": 450},
        {"silence": 528},
        {"freq": 294, "ms": 110},
        {"silence": 53},
        {"freq": 294, "ms": 110},
        {"silence": 53},
        {"freq": 294, "ms": 550},
        {"silence": 428},
        {"freq": 220, "ms": 110},
        {"silence": 53},
        {"freq": 220, "ms": 110},
        {"silence": 53},
        {"freq": 220, "ms": 550},
        {"silence": 815},
        {"freq": 392, "ms": 135},
        {"silence": 28},
        {"freq": 330, "ms": 135},
        {"silence": 28},
        {"freq": 294, "ms": 135},
        {"silence": 28},
        {"freq": 247, "ms": 135},
        {"silence": 28},
        {"sweep": [220, 247], "steps": 6, "ms": 135},
        {"silence": 28},
        {"freq": 220, "ms": 135},
        {"silence": 28},
        {"freq": 196, "ms": 135},
    ],
    # Jingle Bells chorus opening, matching the preview Caleb approved:
    # E E E---, E E E---, E G C-- D E----.
    "jingle_bells": [
        {"freq": 659, "ms": 280},
        {"silence": 30},
        {"freq": 659, "ms": 280},
        {"silence": 30},
        {"freq": 659, "ms": 590},
        {"silence": 40},
        {"freq": 659, "ms": 280},
        {"silence": 30},
        {"freq": 659, "ms": 280},
        {"silence": 30},
        {"freq": 659, "ms": 590},
        {"silence": 40},
        {"freq": 659, "ms": 280},
        {"silence": 30},
        {"freq": 784, "ms": 280},
        {"silence": 30},
        {"freq": 523, "ms": 440},
        {"silence": 30},
        {"freq": 587, "ms": 120},
        {"silence": 30},
        {"freq": 659, "ms": 1210},
    ],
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
    "question": [
        {"freq": 420, "ms": 70},
        {"silence": 40},
        {"freq": 760, "ms": 90},
    ],
    "defeated": [
        {"freq": 640, "ms": 90},
        {"silence": 40},
        {"freq": 260, "ms": 200},
    ],
}

# pigpio default sample is 5 us; keep carrier a multiple of that.
CARRIER_US = 20

VOLUME_WORDS = {"off": 0.0, "quiet": 0.1, "normal": None, "loud": 0.65}


class ArcBuzzer:
    def __init__(self, config, sim=False):
        cfg = config.get("buzzer", {}) or {}
        self.pin = int(cfg.get("pin", 25))
        self.kind = cfg.get("type", "passive")
        self.sim = bool(sim)
        self.tunes = dict(DEFAULT_TUNES)
        self.tunes.update(cfg.get("tunes") or {})
        self.played = []
        try:
            vol = float(cfg.get("volume", 0.35))
        except (TypeError, ValueError):
            vol = 0.35
        self.default_volume = max(0.0, min(1.0, vol))
        self.volume = self.default_volume
        self.muted = False
        self.enabled = False
        self._pi = None
        self._pigpio = None
        self._wid = None
        self._pinbit = 1 << self.pin

        if sim or not cfg.get("enabled", False):
            return
        try:
            import pigpio

            self._pigpio = pigpio
            self._pi = pigpio.pi()
            if not self._pi.connected:
                raise RuntimeError("pigpio daemon not running")
            self._pi.set_mode(self.pin, pigpio.OUTPUT)
            self._pi.write(self.pin, 0)
            self.enabled = True
            self._report()
        except Exception as e:
            print(f"Buzzer unavailable ({e}); running silent.")
            self._pi = None
            self.enabled = False

    # -- volume / mute ---------------------------------------------------

    def _density(self):
        return self.volume * self.volume

    def _report(self):
        state = "muted" if self.muted else f"volume={self.volume:.2f}"
        print(
            f"Buzzer ({self.kind}) on GPIO {self.pin}, {state} "
            f"(density {self._density():.0%}) [wave engine]"
        )

    def set_volume(self, volume):
        """Live loudness 0.0..1.0. Does not rewrite config.json."""
        self.volume = max(0.0, min(1.0, float(volume)))
        if self.volume > 0:
            self.muted = False
        self._report()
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

    def set_muted(self, muted):
        """Sound on/off, keeping the volume setting for when it returns."""
        self.muted = bool(muted)
        self._report()
        return self.muted

    # -- playing -----------------------------------------------------------

    def _stop_wave(self):
        if self._pi is None:
            return
        try:
            self._pi.wave_tx_stop()
        except Exception:
            pass
        if self._wid is not None:
            try:
                self._pi.wave_delete(self._wid)
            except Exception:
                pass
            self._wid = None
        try:
            self._pi.write(self.pin, 0)
        except Exception:
            pass

    def _density_pulses(self, freq):
        """One audio period: square wave whose ON half is density-gated."""
        pigpio = self._pigpio
        period_us = int(round(1_000_000.0 / freq))
        if period_us < CARRIER_US * 2:
            period_us = CARRIER_US * 2
        high_us = period_us // 2
        low_us = period_us - high_us

        n = max(1, high_us // CARRIER_US)
        remainder = high_us - n * CARRIER_US
        n_on = int(round(n * self._density()))
        if self.volume <= 0:
            n_on = 0
        else:
            n_on = max(1, min(n, n_on))

        pulses = []
        acc = 0
        for _ in range(n):
            acc += n_on
            if n_on and acc >= n:
                acc -= n
                pulses.append(pigpio.pulse(self._pinbit, 0, CARRIER_US))
            else:
                pulses.append(pigpio.pulse(0, self._pinbit, CARRIER_US))
        if remainder:
            pulses.append(pigpio.pulse(0, self._pinbit, remainder))
        pulses.append(pigpio.pulse(0, self._pinbit, low_us))
        return pulses

    def _tone(self, freq, seconds):
        """Play one note at the true frequency (Hz), density-gated."""
        if not self.enabled or self._pi is None:
            return
        if self.muted or self.volume <= 0 or seconds <= 0:
            return

        freq = max(50, min(8000, int(round(freq))))

        if self.kind == "active":
            self._pi.write(self.pin, 1)
            time.sleep(seconds)
            self._pi.write(self.pin, 0)
            return

        self._stop_wave()
        try:
            self._pi.wave_add_new()
            self._pi.wave_add_generic(self._density_pulses(freq))
            wid = self._pi.wave_create()
            if wid < 0:
                print(f"Buzzer wave_create failed: {wid}")
                return
            self._wid = wid
            self._pi.wave_send_repeat(wid)
            time.sleep(seconds)
        finally:
            self._stop_wave()

    def _sweep(self, start, end, steps, total):
        if steps < 2:
            self._tone(end, total)
            return
        dt = total / steps
        for i in range(steps):
            f = start + (end - start) * i / (steps - 1)
            self._tone(f, dt)

    def play(self, name):
        """Play a named tune from config (or built-in defaults).

        Returns True when the tune exists and was dispatched. In
        simulation, or when the buzzer is unavailable/muted, the tune
        is recorded in ``played`` without sleeping through its notes;
        tests can therefore assert feedback without real delays.
        """
        notes = self.tunes.get(name)
        if not notes:
            print(f"Unknown tune: {name}")
            return False
        self.played.append(name)
        if self.sim or not self.enabled or self.muted or self.volume <= 0:
            return True
        for note in notes:
            if "silence" in note:
                time.sleep(max(0.0, float(note["silence"]) / 1000.0))
            elif "sweep" in note:
                start, end = note["sweep"]
                steps = int(note.get("steps", 8))
                total = float(note.get("ms", 160)) / 1000.0
                self._sweep(start, end, steps, total)
            elif "freq" in note:
                self._tone(float(note["freq"]),
                           float(note.get("ms", 50)) / 1000.0)
        return True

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

    def stop(self):
        self._stop_wave()

    def close(self):
        self._stop_wave()
        if self._pi is not None:
            try:
                self._pi.write(self.pin, 0)
            except Exception:
                pass
            # Do not pi.stop() - the servos share the same daemon.
            self._pi = None
        self.enabled = False
