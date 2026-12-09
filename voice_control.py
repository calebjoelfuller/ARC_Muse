"""
Optional microphone loop for ARC - a THIN wrapper, on purpose.

All parsing lives in voice_parser.py (pure, tested, no audio deps).
This file only: opens a mic with PyAudio, runs Vosk with the grammar
built from config vocabulary, and hands recognised text to
parse_command(). vosk and pyaudio are imported lazily inside
VoiceController.__init__, so:

- nothing else in ARC_Muse needs them installed,
- `python3 main.py` (keyboard) works without them,
- tests never touch them.

Install with: pip install -r requirements-voice.txt
and have the Vosk model folder from config.json voice.model_path
present (vosk-model-small-en-us-0.15, as in ARC_Grok).
"""

import json
import os
import time

from voice_parser import DEFAULT_BIT_MM, build_grammar


def _saved_place_names(path="places.json"):
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return list(data.keys())
    except (OSError, json.JSONDecodeError):
        pass
    return []


class VoiceController:
    def __init__(self, config):
        try:
            import numpy as np
            import pyaudio
            from vosk import KaldiRecognizer, Model, SetLogLevel
        except ImportError as e:
            raise RuntimeError(
                f"Voice dependencies missing ({e}). Install with: "
                f"pip install -r requirements-voice.txt"
            ) from e
        SetLogLevel(-1)
        self._np = np
        self._recognizer_cls = KaldiRecognizer

        voice = config.get("voice", {})
        self.model_path = voice.get(
            "model_path", "vosk-model-small-en-us-0.15")
        self.sample_rates = voice.get(
            "sample_rates", [44100, 48000, 32000, 22050])
        self.bit_mm = voice.get("bit_mm", DEFAULT_BIT_MM)

        words = list(voice.get("place_words") or [])
        for name in _saved_place_names():
            if name not in words:
                words.append(name)
        self.place_words = words
        self.procedures = list((config.get("procedures") or {}).keys())
        self.objects = list((config.get("objects") or {}).keys())
        self.grammar = build_grammar(
            self.place_words, self.procedures, self.objects)

        self.model = Model(self.model_path)
        self.p = pyaudio.PyAudio()
        self.stream = None
        self.used_rate = None
        for rate in self.sample_rates:
            try:
                self.stream = self.p.open(
                    format=pyaudio.paInt16, channels=1, rate=rate,
                    input=True, frames_per_buffer=4000)
                self.used_rate = rate
                print(f"Microphone opened at {rate} Hz")
                break
            except Exception:
                continue
        if self.stream is None:
            raise RuntimeError("Could not open any microphone sample rate")
        self.stream.start_stream()
        print("Voice controller ready.")

    def allow_place(self, name):
        """Let the next utterance recognise a place just taught."""
        name = (name or "").strip().lower()
        if not name or name in self.place_words:
            return
        self.place_words.append(name)
        self.grammar = build_grammar(
            self.place_words, self.procedures, self.objects)

    def listen_once(self, timeout=6):
        """Return one recognised phrase (lowercase text) or None."""
        print("Speak a command...")
        start = time.time()
        rec = self._recognizer_cls(
            self.model, 16000, json.dumps(self.grammar))
        np = self._np

        while time.time() - start < timeout:
            data = self.stream.read(4000, exception_on_overflow=False)
            audio = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            if self.used_rate != 16000:
                target_len = int(len(audio) * 16000 / self.used_rate)
                indices = np.linspace(0, len(audio) - 1, target_len)
                audio = np.interp(indices, np.arange(len(audio)), audio)
            if rec.AcceptWaveform(audio.astype(np.int16).tobytes()):
                text = json.loads(rec.Result()).get("text", "").strip()
                if text:
                    print(f"Heard: '{text}'")
                    return text.lower()

        text = json.loads(rec.FinalResult()).get("text", "").strip()
        if text:
            print(f"Heard: '{text}'")
            return text.lower()
        return None

    def close(self):
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.p.terminate()
