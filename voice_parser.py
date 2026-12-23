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

ONES_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
TEEN_WORDS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
TENS_WORDS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def number_phrase(value):
    """Spoken phrase for an integer from 0 to 99."""
    value = int(value)
    if value < 10:
        return next(w for w, n in ONES_WORDS.items() if n == value)
    if value < 20:
        return next(w for w, n in TEEN_WORDS.items() if n == value)
    tens, ones = divmod(value, 10)
    tens_word = next(w for w, n in TENS_WORDS.items() if n == tens * 10)
    if ones == 0:
        return tens_word
    ones_word = next(w for w, n in ONES_WORDS.items() if n == ones)
    return f"{tens_word} {ones_word}"


def parse_number_words(words):
    """Parse a 0-99 number from the end of a word list, or None."""
    if not words:
        return None
    if len(words) >= 2 and words[-2] in TENS_WORDS \
            and words[-1] in ONES_WORDS and words[-1] != "zero":
        return TENS_WORDS[words[-2]] + ONES_WORDS[words[-1]]
    last = words[-1]
    for table in (ONES_WORDS, TEEN_WORDS, TENS_WORDS):
        if last in table:
            return table[last]
    return None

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

# Config keys are identifiers, not things a human says. Parser aliases
# can be broader than Vosk grammar names: the small model's lexicon
# does not contain "shochu", so putting it in the grammar only produces
# repeated vocabulary warnings and Vosk ignores the word. The spoken
# grammar therefore uses "bottle"; the parser still accepts the full
# "shochu bottle" if another recogniser ever supplies it.
_OBJECT_SPOKEN_NAMES = {
    "parts_cup": ("parts cup", "parts"),
    "screwdriver": ("screwdriver", "screw driver"),
    "shochu_bottle": ("shochu bottle", "bottle"),
}
_OBJECT_GRAMMAR_NAMES = {
    "parts_cup": ("parts cup", "parts"),
    "screwdriver": ("screwdriver", "screw driver"),
    "shochu_bottle": ("bottle",),
}


def spoken_object_names(object_name):
    names = [str(object_name).replace("_", " ")]
    for alias in _OBJECT_SPOKEN_NAMES.get(object_name, ()):
        if alias not in names:
            names.append(alias)
    return tuple(names)


def grammar_object_names(object_name):
    if object_name in _OBJECT_GRAMMAR_NAMES:
        return _OBJECT_GRAMMAR_NAMES[object_name]
    return (str(object_name).replace("_", " "),)


def _base_phrases(objects=()):
    phrases = [
        "home", "go home", "come here", "rest", "fold", "stretch",
        "quit", "exit", "shutdown",
        "wake", "wake up", "arm", "sleep", "go to sleep", "disarm",
        "more", "less", "again", "status", "report",
        "open", "open gripper", "close", "close gripper",
        "release", "let go", "put it down", "return", "hold",
        "stop", "freeze", "halt",
        "reset", "default",
        "places",
        "personality off", "personality work",
        "personality alive", "personality lively",
        "focus", "relax",
        "volume quiet", "volume normal", "volume loud",
        "volume up", "volume down", "quieter", "louder",
        "be quiet", "speak up",
        # "unmute" is not in the small Vosk lexicon; "sound on" is.
        "mute", "sound on", "sound off",
        "motion full", "motion smooth", "motion raw",
        "full power", "gentle", "slow down",
        "yes", "no", "confirm", "cancel",
        "take a photo", "take photo", "photo", "camera test",
        "look at me", "pour", "pour drink", "pour me", "pour a drink",
        "pour me a drink", "bring", "fetch", "grip", "gripper",
        "voice off", "rock on", "jingle bells",
    ] + list(SEQUENCE_NAMES)

    for obj in objects:
        for spoken in grammar_object_names(obj):
            phrases.append(f"fetch {spoken}")
            phrases.append(f"grasp {spoken}")
            phrases.append(f"grab {spoken}")
            phrases.append(f"grip {spoken}")
            phrases.append(f"get the {spoken}")
            phrases.append(f"fetch the {spoken}")
            phrases.append(f"bring me the {spoken}")
            phrases.append(f"pick up the {spoken}")
            phrases.append(f"take the {spoken}")

    signs = ["", "minus ", "negative "]
    for names in JOINT_VOICE_NAMES.values():
        for name in names:
            for sign in signs:
                # Every five degrees: useful precision without making
                # the grammar so large that similar numbers confuse it.
                for value in range(0, 91, 5):
                    if sign and value == 0:
                        continue
                    phrases.append(
                        f"{name} {sign}{number_phrase(value)}".strip())

    for direction in DIR_GRAMMAR:
        phrases.append(direction)
        phrases.append(f"{direction} a bit")
        # Unitless numbers are millimetres, matching typed nudges:
        # "up ten" = up 10 mm, "forward thirty" = forward 30 mm.
        for value in range(5, 51, 5):
            phrases.append(f"{direction} {number_phrase(value)}")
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
    # Polite variants for common commands. Generating "please" before
    # every phrase would bloat/confuse the grammar for little gain.
    for phrase in (
            "wake", "wake up", "sleep", "home", "stop", "open",
            "release", "return", "hold", "take a photo", "look at me"):
        phrases.append(f"please {phrase}")
        phrases.append(f"{phrase} please")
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
    words = text.split()
    if text in CARTESIAN_DIRS:
        # Bare "up" / "forward" means one standard nudge.
        mm = bit_mm
    elif len(words) >= 2 and words[0] in CARTESIAN_DIRS \
            and parse_number_words(words[1:]) is not None \
            and not any(unit in text for unit in CM_UNITS + MM_UNITS):
        # "up ten" / "down fifty": unitless voice nudges are mm.
        mm = parse_number_words(words[1:])
    elif "bit" in text:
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
    # Natural-speech filler that does not change the command.
    for prefix in (
            "can you ", "could you ", "would you ", "please ",
            "hey arc ", "arc ", "robot "):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    if text.endswith(" please"):
        text = text[:-len(" please")].strip()
    words = text.split()
    place_words = set(place_words)
    procedures = set(procedures)
    objects = tuple(objects)

    # Exact matches for state-changing commands. In particular,
    # "forward wake" must not wake ARC merely because it contains
    # the word wake. Stop remains deliberately sensitive below.
    if text in ("quit", "exit", "shutdown"):
        return {"action": "quit"}

    if text in ("wake", "wake up", "arm"):
        return {"action": "wake"}

    if text in ("sleep", "go to sleep", "disarm"):
        return {"action": "sleep"}
    if text in ("pour", "pour drink", "pour me", "pour a drink",
                "pour me a drink"):
        return {"action": "pour"}
    if text == "voice off":
        return {"action": "voice_off"}
    if text == "rock on":
        return {"action": "rock_on"}
    if text == "jingle bells":
        return {"action": "jingle_bells"}
    if text in ("bring", "fetch", "get"):
        return {"action": "fetch_unspecified"}
    if text in ("grip", "gripper", "grasp", "grab"):
        return {"action": "grasp_unspecified"}

    if any(w in words for w in ["stop", "freeze", "halt"]):
        return {"action": "stop"}
    if text in ("status", "report"):
        return {"action": "status"}
    if text == "look at me":
        return {"action": "sequence", "name": "point"}
    if text in ("full power",):
        return {"action": "motion", "profile": "full"}
    if text in ("gentle", "slow down"):
        return {"action": "motion", "profile": "smooth"}
    if text == "be quiet":
        return {"action": "sound", "on": False}
    if text == "speak up":
        return {"action": "volume", "delta": 0.1}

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
    if words and words[0] in ("fetch", "get", "bring", "pick", "take"):
        obj = _find_object(text, objects)
        if obj:
            return {"action": "fetch", "object": obj}
        if text not in procedures:
            return None

    if words and words[0] in ("grasp", "grab", "grip"):
        obj = _find_object(text, objects)
        if obj:
            return {"action": "grasp", "object": obj}
        return {"action": "grasp_unspecified"}

    if "return" in words:
        return {"action": "return"}

    if "release" in words or text in ("let go", "put it down"):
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

    if "home" in words or text == "come here":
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

    if "more" in words or text == "again":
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

    negative = "minus" in text or "negative" in text
    angle = parse_number_words(words)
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
