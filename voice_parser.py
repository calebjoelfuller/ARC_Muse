"""
Voice *text* parsing for ARC - decoupled from any microphone.

This module knows nothing about Vosk, PyAudio or audio. It turns a
recognised (or typed) sentence into a command dict, exactly as
ARC_Grok's parse_command did, but pure and unit-testable. The actual
mic loop lives in voice_control.py and imports its speech deps lazily.

Changes from ARC_Grok's parser, all deliberate:
- "close" no longer maps to a gripper close preset (there isn't one).
  It returns {"action": "grasp_unspecified"} and the executor explains
  that grasping needs an object: "grasp pen".
- Bench-assistant phrases are first class: "fetch screwdriver",
  "return", "hold", "release", "wake", "sleep".
- Objects are a parser parameter (from config), like places and
  procedures already were.
"""

JOINT_VOICE_NAMES = {
    "base": ["base"],
    "shoulder": ["shoulder"],
    "elbow": ["elbow"],
    "wrist_pitch": ["wrist pitch", "pitch"],
    "wrist_roll": ["wrist roll", "roll", "yaw"],
    "gripper": ["gripper", "grip"],
}

NUMBER_WORDS = {
    "zero": 0, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

CARTESIAN_DIRS = {
    "forwards": (1, 0, 0),
    "forward": (1, 0, 0),
    "backwards": (-1, 0, 0),
    "backward": (-1, 0, 0),
    "back": (-1, 0, 0),
    "left": (0, 1, 0),
    "right": (0, -1, 0),
    "up": (0, 0, 1),
    "down": (0, 0, -1),
}

DIR_GRAMMAR = ["forward", "forwards", "back", "left", "right", "up", "down"]
CM_UNITS = ["centimetre", "centimeter", "centimetres", "centimeters"]
MM_UNITS = ["millimetre", "millimeter", "millimetres", "millimeters"]

DEFAULT_BIT_MM = 5

SEQUENCE_NAMES = (
    "wave", "nod", "yes", "shake", "confused", "point", "drop",
)

DEFAULT_PLACE_WORDS = (
    "torch", "pencil", "paper", "cup", "tool", "bin", "box", "mark",
    "spot", "handover",
)

DEFAULT_OBJECTS = ("pen", "screwdriver", "pliers", "parts_cup", "parts")

_OBJECT_ALIASES = {"parts": "parts_cup", "partscup": "parts_cup"}

# Config keys are identifiers, not things a human says. Grammar phrases
# must use spoken names: "fetch shochu bottle", never
# "fetch shochu_bottle".
_OBJECT_SPOKEN_NAMES = {
    "parts_cup": ("parts cup", "parts"),
    "shochu_bottle": ("shochu bottle", "bottle"),
}


def spoken_object_names(object_name):
    names = [str(object_name).replace("_", " ")]
    for alias in _OBJECT_SPOKEN_NAMES.get(object_name, ()):
        if alias not in names:
            names.append(alias)
    return tuple(names)


def _base_phrases(objects=()):
    phrases = [
        "home", "rest", "fold", "stretch",
        "quit", "exit", "shutdown",
        "wake", "arm", "sleep", "disarm",
        "more", "less",
        "open", "open gripper", "close", "close gripper",
        "release", "let go", "return", "hold",
        "stop", "freeze",
        "reset", "default",
        "places",
        "personality off", "personality work",
        "personality alive", "personality lively",
        "focus", "relax",
        "volume quiet", "volume normal", "volume loud",
        "volume up", "volume down", "quieter", "louder",
        "mute", "unmute", "sound on", "sound off",
        "motion full", "motion smooth", "motion raw",
        "yes", "no", "confirm", "cancel",
        "take a photo", "take photo", "photo", "camera test",
    ] + list(SEQUENCE_NAMES)

    for obj in objects:
        for spoken in spoken_object_names(obj):
            phrases.append(f"fetch {spoken}")
            phrases.append(f"grasp {spoken}")
            phrases.append(f"grab {spoken}")
            phrases.append(f"get the {spoken}")
            phrases.append(f"fetch the {spoken}")

    signs = ["", "minus ", "negative "]
    for names in JOINT_VOICE_NAMES.values():
        for name in names:
            for sign in signs:
                for num in NUMBER_WORDS:
                    if sign and num == "zero":
                        continue
                    phrases.append(f"{name} {sign}{num}".strip())

    for direction in DIR_GRAMMAR:
        phrases.append(f"{direction} a bit")
        phrases.append(f"{direction} a centimetre")
        phrases.append(f"{direction} a centimeter")
        for count in COUNT_WORDS:
            if count == "one":
                phrases.append(f"{direction} one centimetre")
                phrases.append(f"{direction} one centimeter")
            else:
                phrases.append(f"{direction} {count} centimetres")
                phrases.append(f"{direction} {count} centimeters")
        for count in ("five", "ten", "twenty"):
            phrases.append(f"{direction} {count} millimetres")
            phrases.append(f"{direction} {count} millimeters")
    return phrases


def build_grammar(place_words=(), procedures=(), objects=()):
    """Full Vosk grammar phrase list for the given vocabulary."""
    phrases = _base_phrases(objects)
    for name in place_words:
        name = str(name).strip().lower()
        if not name:
            continue
        phrases.append(f"remember {name}")
        phrases.append(f"save {name}")
        phrases.append(f"forget {name}")
        phrases.append(f"go {name}")
        phrases.append(f"go to {name}")
    for name in procedures:
        name = str(name).strip().lower()
        if name:
            phrases.append(name)
            phrases.append(f"procedure {name}")
    # De-duplicate while preserving order.
    return list(dict.fromkeys(phrases))


def _word_in(text, word):
    return word in text.split()


def _find_object(text, objects):
    # Longest spoken name first, so "shochu bottle" wins over "bottle"
    # and "parts cup" wins over "parts".
    candidates = []
    for obj in objects:
        for spoken in spoken_object_names(obj):
            candidates.append((len(spoken), spoken, obj))
    for _, spoken, obj in sorted(candidates, reverse=True):
        if text == spoken or text.endswith(f" {spoken}"):
            return obj
    for alias, real in _OBJECT_ALIASES.items():
        if alias in text.split() and real in objects:
            return real
    return None


def _parse_nudge(text, bit_mm):
    vec = None
    for word, direction in sorted(
            CARTESIAN_DIRS.items(), key=lambda item: len(item[0]),
            reverse=True):
        if _word_in(text, word):
            vec = direction
            break
    if vec is None:
        return None

    mm = None
    if "bit" in text:
        mm = bit_mm
    elif any(unit in text for unit in CM_UNITS):
        count = 1
        for word, value in COUNT_WORDS.items():
            if _word_in(text, word):
                count = value
                break
        mm = count * 10
    elif any(unit in text for unit in MM_UNITS):
        count = 10
        for word, value in list(COUNT_WORDS.items()) + list(NUMBER_WORDS.items()):
            if _word_in(text, word):
                count = value
                break
        mm = count
    else:
        return None

    return {
        "action": "nudge",
        "dx": vec[0] * mm,
        "dy": vec[1] * mm,
        "dz": vec[2] * mm,
    }


def _place_name(text, place_words):
    words = text.split()
    if not words:
        return None
    name = words[-1]
    if name in place_words:
        return name
    return None


def parse_command(text, bit_mm=DEFAULT_BIT_MM, place_words=(),
                  procedures=(), objects=DEFAULT_OBJECTS):
    """Parse recognised text into a command dict, or None."""
    if not text:
        return None

    text = text.lower().strip()
    words = text.split()
    place_words = set(place_words)
    procedures = set(procedures)
    objects = tuple(objects)

    if any(w in words for w in ["quit", "exit", "shutdown"]):
        return {"action": "quit"}

    if any(w in words for w in ["wake", "arm"]):
        return {"action": "wake"}

    if any(w in words for w in ["sleep", "disarm"]):
        return {"action": "sleep"}

    if any(w in words for w in ["stop", "freeze"]):
        return {"action": "stop"}

    if text in ("yes", "confirm"):
        return {"action": "confirm"}
    if text in ("no", "cancel"):
        return {"action": "cancel"}
    if text in ("take a photo", "take photo", "photo", "camera test"):
        return {"action": "photo"}
    if words[:1] == ["motion"] and len(words) > 1:
        aliases = {"full": "full", "raw": "full",
                   "smooth": "smooth", "scurve": "smooth",
                   "sine": "smooth", "smootherstep": "smooth"}
        if words[1] in aliases:
            return {"action": "motion", "profile": aliases[words[1]]}
        return None

    if words[:1] == ["personality"] and len(words) > 1:
        if words[1] in ("off", "work", "alive", "lively"):
            return {"action": "personality", "mode": words[1]}
        return None

    if words == ["focus"]:
        return {"action": "focus", "on": True}

    if words == ["relax"]:
        return {"action": "focus", "on": False}

    # Bench assistant: fetch / grasp a named object.
    if words and words[0] in ("fetch", "get"):
        obj = _find_object(text, objects)
        if obj:
            return {"action": "fetch", "object": obj}
        return None

    if words and words[0] in ("grasp", "grab"):
        obj = _find_object(text, objects)
        if obj:
            return {"action": "grasp", "object": obj}
        return {"action": "grasp_unspecified"}

    if "return" in words:
        return {"action": "return"}

    if "release" in words or text == "let go":
        return {"action": "release"}

    if "hold" in words:
        return {"action": "hold"}

    if "reset" in words or "default" in words:
        return {"action": "reset"}

    if "places" in words:
        return {"action": "list_places"}

    if words and words[0] in ("remember", "save"):
        name = _place_name(text, place_words)
        if name:
            return {"action": "remember", "name": name}
        return None

    if words and words[0] == "forget":
        name = _place_name(text, place_words)
        if name:
            return {"action": "forget", "name": name}
        return None

    if "mute" in words or words[:2] == ["sound", "off"]:
        return {"action": "sound", "on": False}

    if "unmute" in words or words[:2] == ["sound", "on"]:
        return {"action": "sound", "on": True}

    if words and words[0] == "volume" and len(words) > 1:
        return {"action": "volume", "level": words[1]}

    if "quieter" in words:
        return {"action": "volume", "delta": -0.1}

    if "louder" in words:
        return {"action": "volume", "delta": 0.1}

    if "home" in words:
        return {"action": "home"}

    if any(w in words for w in ["rest", "fold"]):
        return {"action": "rest"}

    if "stretch" in words:
        return {"action": "pose", "name": "stretch"}

    if words and words[0] == "go":
        name = _place_name(text, place_words)
        if name:
            return {"action": "go_place", "name": name}

    if "open" in words:
        return {"action": "gripper_open"}

    if "close" in words:
        # No hard close exists any more - see module docstring.
        return {"action": "grasp_unspecified"}

    if "more" in words:
        return {"action": "more"}

    if "less" in words:
        return {"action": "less"}

    # Exact matches only: "take a photo" must not trigger the "take"
    # procedure merely because it contains the word take.
    if text in procedures:
        return {"action": "procedure", "name": text}
    if words[:1] == ["procedure"] and len(words) == 2 \
            and words[1] in procedures:
        return {"action": "procedure", "name": words[1]}

    if text in SEQUENCE_NAMES:
        return {"action": "sequence", "name": text}

    nudge = _parse_nudge(text, bit_mm)
    if nudge is not None:
        return nudge

    angle = None
    negative = "minus" in text or "negative" in text
    for word, val in NUMBER_WORDS.items():
        if _word_in(text, word):
            angle = val
            break
    if angle is None:
        return None
    if negative:
        angle = -angle

    spoken = []
    for joint, names in JOINT_VOICE_NAMES.items():
        for name in names:
            spoken.append((name, joint))
    spoken.sort(key=lambda item: len(item[0]), reverse=True)

    for name, joint in spoken:
        if name in text:
            return {"action": "move", "joint": joint, "angle": angle}

    return None
