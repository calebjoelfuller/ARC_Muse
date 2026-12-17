"""
Sequences, procedures and nudge memory - kept from ARC_Grok, adapted
to ARC_Muse's Robot (ramped move_all, per-object grasp, arm/disarm is
enforced inside Robot, so every step here is safety-checked for free).

Sequences are short personality moves (wave, nod...) and usually
restore the pose they started from.
Procedures are tasks: joints, pose, place, gripper, grasp, nudge,
beep, sequence, or another procedure.

Procedure step forms (in config.json):
  {"joints": {...}}          absolute joint move
  {"pose": "home"}           config pose
  {"place": "torch"}         taught place (handled by dispatch)
  {"gripper": "open"}        the ONLY gripper preset: open.
                             There is no "close" preset any more.
  {"grasp": "screwdriver"}   close to that object's grasp angle only
  {"nudge": {"dx":..,"dy":..,"dz":..}}
  {"beep": "ack"}
  {"sequence": "wave"} / {"procedure": "give"}
  any step may add "hold": seconds to wait after the step
"""

def _hold(robot, seconds):
    """Wait between steps, honouring cooperative stop and sim mode."""
    remaining = max(0.0, float(seconds))
    while remaining > 0:
        if hasattr(robot, "check_stop"):
            robot.check_stop()
        chunk = min(0.05, remaining)
        if hasattr(robot, "_sleep"):
            robot._sleep(chunk)
        remaining -= chunk
    if hasattr(robot, "check_stop"):
        robot.check_stop()


class NudgeMemory:
    """Remember the last Cartesian nudge so 'more' / 'less' refine it."""

    def __init__(self, default_bit=5.0, min_bit=1.0):
        self.default_bit = float(default_bit)
        self.min_bit = float(min_bit)
        self.last = None

    def set(self, dx, dy, dz):
        self.last = (float(dx), float(dy), float(dz))
        return self.last

    def more(self):
        if self.last is None:
            return None
        return self.last

    def less(self):
        if self.last is None:
            return None
        dx, dy, dz = self.last
        dx, dy, dz = -0.5 * dx, -0.5 * dy, -0.5 * dz
        mag = (dx * dx + dy * dy + dz * dz) ** 0.5
        if mag > 0 and mag < self.min_bit:
            scale = self.min_bit / mag
            dx, dy, dz = dx * scale, dy * scale, dz * scale
        self.last = (dx, dy, dz)
        return self.last


def play_sequence(robot, name):
    sequences = robot.config.get("sequences", {})
    if name not in sequences:
        print(f"Unknown sequence: {name}")
        return False

    seq = sequences[name]
    saved = robot.get_current_angles()
    print(f"Sequence: {name}")

    for step in seq.get("steps", []):
        if hasattr(robot, "check_stop"):
            robot.check_stop()
        hold = float(step.get("hold", 0.2))
        if "add" in step:
            current = robot.get_current_angles()
            moves = {
                joint: current.get(joint, 0) + delta
                for joint, delta in step["add"].items()
            }
            robot.move_all(moves, quiet=True, profile="smooth")
        else:
            moves = {
                joint: angle
                for joint, angle in step.items()
                if joint not in ("hold", "add")
            }
            if moves:
                robot.move_all(moves, quiet=True, profile="smooth")
        _hold(robot, hold)

    if seq.get("restore", True):
        robot.move_all(saved, quiet=True, profile="smooth")
        print("Sequence done (restored).")
    else:
        print("Sequence done.")
    return True


def step_to_command(step):
    """Turn one procedure step into a dispatch command (or None = wait)."""
    if "procedure" in step:
        return {"action": "procedure", "name": step["procedure"]}
    if "sequence" in step:
        return {"action": "sequence", "name": step["sequence"]}
    if "pose" in step:
        return {"action": "pose", "name": step["pose"]}
    if "place" in step:
        return {"action": "go_place", "name": step["place"]}
    if "grasp" in step:
        return {"action": "grasp", "object": step["grasp"]}
    if "gripper" in step:
        preset = step["gripper"]
        if preset == "open":
            return {"action": "gripper_open"}
        # Deliberately no "close": grasping is per-object now.
        print(f"Ignoring gripper step '{preset}': only 'open' exists; "
              f"use a grasp step with an object name.")
        return None
    if "beep" in step:
        return {"action": "beep", "tune": step["beep"]}
    if "nudge" in step:
        nudge = step["nudge"] or {}
        return {
            "action": "nudge",
            "dx": float(nudge.get("dx", 0)),
            "dy": float(nudge.get("dy", 0)),
            "dz": float(nudge.get("dz", 0)),
        }
    if "joints" in step:
        return {"action": "joints", "angles": step["joints"]}
    return None


def play_procedure(robot, name, dispatch, depth=0):
    procedures = robot.config.get("procedures", {})
    if name not in procedures:
        print(f"Unknown procedure: {name}")
        return False
    if depth > 4:
        print(f"Procedure '{name}' nested too deep")
        return False

    print(f"Procedure: {name}")
    for step in procedures[name].get("steps", []):
        if hasattr(robot, "check_stop"):
            robot.check_stop()
        cmd = step_to_command(step)
        if cmd is not None:
            if cmd.get("action") == "procedure":
                play_procedure(robot, cmd["name"], dispatch, depth + 1)
            else:
                dispatch(cmd)
        hold = float(step.get("hold", 0))
        if hold > 0:
            _hold(robot, hold)
    print(f"Procedure done: {name}")
    return True
