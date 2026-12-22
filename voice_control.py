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

import contextlib
import json
import math
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from voice_parser import DEFAULT_BIT_MM, build_grammar

DEFAULT_MODEL_NAME = "vosk-model-small-en-us-0.15"
DEFAULT_MODEL_URL = (
    "https://alphacephei.com/vosk/models/"
    "vosk-model-small-en-us-0.15.zip")


@contextlib.contextmanager
def _suppress_native_stderr():
    """Hide ALSA/JACK probing noise from PyAudio's C library.

    The Microsoft LifeCam works through ALSA; PyAudio also probes JACK
    and prints alarming errors when no JACK server exists. Those lines
    are not voice failures.
    """
    try:
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        yield
        return
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def _is_valid_model(path):
    path = Path(path)
    return (
        (path / "am" / "final.mdl").is_file()
        and (path / "conf" / "mfcc.conf").is_file()
        and (path / "graph").is_dir())


def model_candidates(configured_path):
    """Places ARC_Muse looks for the Vosk model, in order."""
    configured = Path(str(configured_path or DEFAULT_MODEL_NAME)).expanduser()
    script_dir = Path(__file__).resolve().parent
    home = Path.home()
    candidates = []
    if configured.is_absolute():
        candidates.append(configured)
    else:
        candidates.extend([
            Path.cwd() / configured,
            script_dir / configured,
            script_dir.parent / configured,
            home / "ARC Robot" / "ARC_Grok" / configured,
            home / "ARC_Grok" / configured,
            home / configured,
        ])
    # De-duplicate while preserving order.
    return list(dict.fromkeys(candidates))


def resolve_model_path(configured_path):
    """Return (valid_model_path_or_None, searched_candidates)."""
    candidates = model_candidates(configured_path)
    for candidate in candidates:
        if _is_valid_model(candidate):
            return candidate, candidates
    return None, candidates


def setup_voice_model(config):
    """Find the Vosk model, downloading the small English one if absent."""
    voice = config.get("voice", {}) or {}
    configured = voice.get("model_path", DEFAULT_MODEL_NAME)
    existing, _ = resolve_model_path(configured)
    if existing is not None:
        return existing

    configured_path = Path(str(configured)).expanduser()
    if configured_path.is_absolute():
        destination = configured_path
    else:
        destination = Path(__file__).resolve().parent / configured_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = str(voice.get("model_url") or DEFAULT_MODEL_URL)
    archive = destination.parent / f"{destination.name}.zip.part"
    print(f"Downloading Vosk model (~40 MB) from {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, \
                archive.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        with zipfile.ZipFile(archive) as bundle:
            root = destination.parent.resolve()
            for member in bundle.infolist():
                target = (root / member.filename).resolve()
                if root != target and root not in target.parents:
                    raise RuntimeError(
                        f"Unsafe path in model archive: {member.filename}")
            bundle.extractall(root)
    finally:
        archive.unlink(missing_ok=True)
    if not _is_valid_model(destination):
        raise RuntimeError(
            f"Downloaded model did not validate at {destination}")
    return destination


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


def _result_confidences(result):
    words = result.get("result") or []
    return [
        float(word["conf"]) for word in words
        if isinstance(word, dict) and "conf" in word
    ]


def _result_confidence(result):
    """Average Vosk word confidence, or None if unavailable."""
    confidences = _result_confidences(result)
    if not confidences:
        return None
    return sum(confidences) / len(confidences)


def list_input_devices():
    """List PyAudio input devices without loading the Vosk model."""
    try:
        import pyaudio
    except ImportError as e:
        raise RuntimeError(
            f"PyAudio missing ({e}). Install voice dependencies first."
        ) from e
    with _suppress_native_stderr():
        audio = pyaudio.PyAudio()
    try:
        devices = []
        for index in range(audio.get_device_count()):
            info = audio.get_device_info_by_index(index)
            if int(info.get("maxInputChannels", 0)) > 0:
                devices.append({
                    "index": index,
                    "name": info.get("name", ""),
                    "channels": int(info.get("maxInputChannels", 0)),
                    "sample_rate": int(info.get("defaultSampleRate", 0)),
                })
        return devices
    finally:
        audio.terminate()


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

        resolved_model, searched = resolve_model_path(self.model_path)
        if resolved_model is None:
            places = "\n".join(f"  - {path}" for path in searched)
            raise RuntimeError(
                "Vosk model not found. No reboot needed. Run "
                "'voice setup' inside ARC to download it, or place "
                f"{DEFAULT_MODEL_NAME} in one of:\n{places}")
        self.model_path = str(resolved_model)
        print(f"Vosk model: {self.model_path}")
        self.model = Model(self.model_path)
        with _suppress_native_stderr():
            self.p = pyaudio.PyAudio()
        self.input_device_index = self._choose_input_device(voice)
        self.stream = None
        self.used_rate = None
        for rate in self.sample_rates:
            try:
                kwargs = {}
                if self.input_device_index is not None:
                    kwargs["input_device_index"] = self.input_device_index
                with _suppress_native_stderr():
                    self.stream = self.p.open(
                        format=pyaudio.paInt16, channels=1, rate=rate,
                        input=True, frames_per_buffer=4000, **kwargs)
                self.used_rate = rate
                print(f"Microphone opened at {rate} Hz"
                      + (f" (device {self.input_device_index})"
                         if self.input_device_index is not None else ""))
                break
            except Exception:
                continue
        if self.stream is None:
            self.p.terminate()
            raise RuntimeError("Could not open any microphone sample rate")
        self.stream.start_stream()
        self._recognizer = self._make_recognizer()
        print("Voice controller ready.")

    def _make_recognizer(self):
        """Build the grammar recogniser once, not once per utterance.

        Rebuilding it for every command was slow and repeated Vosk's
        vocabulary warnings on every listen. Native stderr is also
        suppressed during construction as a belt-and-braces measure;
        grammar phrases should use only words in the model lexicon.
        """
        with _suppress_native_stderr():
            recognizer = self._recognizer_cls(
                self.model, 16000, json.dumps(self.grammar))
        if hasattr(recognizer, "SetWords"):
            recognizer.SetWords(True)
        return recognizer

    def _choose_input_device(self, voice):
        """Choose by configured index or case-insensitive name fragment."""
        configured = voice.get("input_device")
        name_fragment = str(voice.get("input_device_name") or "").lower()
        if configured is not None:
            return int(configured)
        if not name_fragment:
            return None
        for index in range(self.p.get_device_count()):
            info = self.p.get_device_info_by_index(index)
            if int(info.get("maxInputChannels", 0)) <= 0:
                continue
            if name_fragment in str(info.get("name", "")).lower():
                print(f"Microphone selected: {index}: {info.get('name')}")
                return index
        print(f"No microphone matching {name_fragment!r}; using default.")
        return None

    def allow_place(self, name):
        """Let the next utterance recognise a place just taught."""
        name = (name or "").strip().lower()
        if not name or name in self.place_words:
            return
        self.place_words.append(name)
        self.grammar = build_grammar(
            self.place_words, self.procedures, self.objects)
        self._recognizer = self._make_recognizer()

    def listen_result(self, timeout=6, prompt=False, stop_event=None):
        """Return transcript plus confidence and microphone level.

        Level is RMS dBFS over the listening window: roughly -60 is a
        quiet room, -35 to -20 is healthy speech, and near 0 is clipping.
        """
        if prompt:
            print("Speak a command...")
        start = time.time()
        rec = self._recognizer
        if hasattr(rec, "Reset"):
            rec.Reset()
        np = self._np
        peak = 0.0
        square_sum = 0.0
        sample_count = 0

        def finish(result):
            text = result.get("text", "").strip().lower()
            rms = math.sqrt(square_sum / sample_count) \
                if sample_count else 0.0
            level = 20 * math.log10(rms / 32768.0) if rms > 0 else -90.0
            peak_db = 20 * math.log10(peak / 32768.0) \
                if peak > 0 else -90.0
            confidences = _result_confidences(result)
            return {
                "text": text or None,
                "confidence": _result_confidence(result),
                "min_confidence": min(confidences) if confidences else None,
                "level_dbfs": level,
                "peak_dbfs": peak_db,
            }

        while time.time() - start < timeout and not (
                stop_event is not None and stop_event.is_set()):
            data = self.stream.read(4000, exception_on_overflow=False)
            audio = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            if len(audio):
                peak = max(peak, float(np.max(np.abs(audio))))
                square_sum += float(np.sum(audio * audio))
                sample_count += len(audio)
            if self.used_rate != 16000:
                target_len = int(len(audio) * 16000 / self.used_rate)
                indices = np.linspace(0, len(audio) - 1, target_len)
                audio = np.interp(indices, np.arange(len(audio)), audio)
            if rec.AcceptWaveform(audio.astype(np.int16).tobytes()):
                result = json.loads(rec.Result())
                if result.get("text", "").strip():
                    heard = finish(result)
                    print(f"Heard: '{heard['text']}'")
                    return heard

        result = json.loads(rec.FinalResult())
        heard = finish(result)
        if heard["text"]:
            print(f"Heard: '{heard['text']}'")
        return heard

    def listen_once(self, timeout=6):
        """Return one recognised phrase (lowercase text) or None."""
        return self.listen_result(timeout=timeout)["text"]

    def close(self):
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.p.terminate()
