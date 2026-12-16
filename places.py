"""
Named places: a joint pose captured where the arm is standing.
Kept from ARC_Grok (it worked well), lightly cleaned.

Config poses (home, rest, stretch) live in config.json. Places you
teach with "remember" are written to places.json next to main.py and
are gitignored, so a git pull never wipes them. Bench-assistant slot
and handover positions are taught places too - see bench.py.
"""

import json
import os
import re

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,20}$")


class PlaceBook:
    def __init__(self, path="places.json"):
        self.path = path
        self.places = {}
        self.load()

    def load(self):
        if not os.path.exists(self.path):
            self.places = {}
            return
        try:
            with open(self.path, "r") as f:
                data = json.load(f)
            self.places = data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError) as e:
            print(f"Could not read {self.path}: {e}")
            self.places = {}

    def save(self):
        # Atomic replace: a power cut mid-save must not corrupt the
        # taught places ARC relies on for bench work.
        tmp_path = f"{self.path}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(self.places, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self.path)

    def names(self):
        return sorted(self.places.keys())

    def get(self, name):
        return self.places.get(name)

    def remember(self, name, joints, xyz=None):
        name = (name or "").strip().lower()
        if not NAME_RE.match(name):
            print("Place name: one word, letters/numbers, e.g. torch")
            return False
        entry = {"joints": {k: round(float(v), 2) for k, v in joints.items()}}
        if xyz is not None:
            entry["xyz"] = [round(float(n), 1) for n in xyz]
        self.places[name] = entry
        self.save()
        where = ""
        if xyz is not None:
            where = f"  grip x={xyz[0]:.0f} y={xyz[1]:.0f} z={xyz[2]:.0f}"
        print(f"Remembered place '{name}'{where}")
        return True

    def forget(self, name):
        name = (name or "").strip().lower()
        if name not in self.places:
            print(f"No place named '{name}'")
            return False
        del self.places[name]
        self.save()
        print(f"Forgot place '{name}'")
        return True

    def format_list(self):
        if not self.places:
            return "No places yet. Move the arm, then: remember torch"
        lines = ["Places:"]
        for name in self.names():
            entry = self.places[name]
            xyz = entry.get("xyz")
            if xyz and len(xyz) == 3:
                lines.append(
                    f"  {name:12}  x={xyz[0]:7.1f} y={xyz[1]:7.1f} z={xyz[2]:7.1f}"
                )
            else:
                lines.append(f"  {name}")
        return "\n".join(lines)
