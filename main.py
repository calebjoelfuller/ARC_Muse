#!/usr/bin/env python3
"""
ARC_Muse - main orchestration / CLI.

    python3 main.py            real arm (needs pigpiod running)
    python3 main.py --sim      simulation: mock servos, runs anywhere

ARC starts DISARMED, folded at REST, and does not move. Type `wake`:
it arms and rises to HOME (basic alert) - that rise is the sign it's on.

Commands:
  wake / arm            arm + rise to home      sleep / disarm   back to rest, disarm
  <joint> <angle>       e.g. shoulder -30   (aliases: pitch, roll, grip)
  pose <name>           home / rest / stretch (bare name works too)
  go <place>            go to a taught place
  remember <place>      teach current position as a place
  forget <place>        forget a place          places   list places
  forward|back|left|right|up|down [mm]          Cartesian nudge
  more / less           repeat last nudge / repeat it halved, reversed
  open                  open the gripper (the only gripper preset)
  grasp <object>        close onto an object at ITS grasp angle
  release               open the gripper here
  fetch <object>        bench assistant: slot -> handover
  return                bench assistant: handover -> slot
  hold                  bench assistant: hold carried object at handover
  sequence <name>       wave / nod / yes / shake / ...
  procedure <name>      take / give / ...
  beep [tune]           ack / happy / sad / warn / rest / ...
  sound on|off          buzzer on/off (mute keeps the volume setting)
  volume [0..1|up|down|quiet|normal|loud|off]   buzzer volume (bare = report)
  status                joint angles + grip xyz (kinematics)
  parse <text>          test the voice parser on a phrase, no motion
  voice                 enter voice mode (needs requirements-voice.txt)
  quit                  rest (if armed), detach, exit
"""

import argparse
import sys
from time import sleep

from behaviors import NudgeMemory, play_procedure, play_sequence
from bench import BenchAssistant
from kinematics import Kinematics
from places import PlaceBook
from robot import Robot
from sounds import ArcBuzzer
from voice_parser import parse_command

JOINT_ALIASES = {
    "base": "base",
    "shoulder": "shoulder",
    "elbow": "elbow",
    "pitch": "wrist_pitch",
    "wrist_pitch": "wrist_pitch",
    "roll": "wrist_roll",
    "wrist_roll": "wrist_roll",
    "yaw": "wrist_roll",
    "gripper": "gripper",
    "grip": "gripper",
}

CARTESIAN = {
    "forward": (1, 0, 0),
    "back": (-1, 0, 0),
    "left": (0, 1, 0),
    "right": (0, -1, 0),
    "up": (0, 0, 1),
    "down": (0, 0, -1),
}


class Context:
    """Everything execute() needs, in one bag (ARC_Grok passed 8 args)."""

    def __init__(self, robot, kin, places, bench, memory, sound):
        self.robot = robot
        self.kin = kin
        self.places = places
        self.bench = bench
        self.memory = memory
        self.sound = sound


def apply_nudge(ctx, dx, dy, dz, remember=True):
    robot = ctx.robot
    q, reached, target, error, clamped = ctx.kin.cartesian_step(
        robot.get_current_angles(), dx, dy, dz)
    robot.move_all(q)
    if remember:
        ctx.memory.set(dx, dy, dz)
    extra = "  HIT TABLE LIMIT (z_min)" if clamped else ""
    print(
        f"target x={target[0]:.1f} y={target[1]:.1f} z={target[2]:.1f}  "
        f"reached x={reached[0]:.1f} y={reached[1]:.1f} z={reached[2]:.1f}  "
        f"err {error:.1f} mm{extra}"
    )
    if ctx.sound:
        ctx.sound.warn() if clamped else ctx.sound.ack()


def go_named(ctx, name):
    """Config pose first, then a remembered place."""
    if name in ctx.robot.poses:
        return ctx.robot.go_to_pose(name)
    entry = ctx.places.get(name) if ctx.places else None
    if not entry:
        print(f"Unknown pose or place: {name}")
        return False
    print(f"Going to place: {name}")
    ctx.robot.move_all(entry.get("joints") or {})
    return True


def execute(ctx, cmd):
    """Run one command dict (from the CLI parser or the voice parser)."""
    robot, sound = ctx.robot, ctx.sound
    action = cmd.get("action")
    try:
        if action == "wake":
            robot.arm()
            if sound:
                sound.ack()
        elif action == "sleep":
            robot.sleep()
            if sound:
                sound.rest()
        elif action == "quit":
            pass  # handled by the loops (they must break)
        elif action == "stop":
            print("Holding position. (Grip timeout still applies.)")
            if sound:
                sound.ack()
        elif action == "home":
            robot.home()
        elif action == "rest":
            robot.rest()
        elif action == "reset":
            robot.go_to_pose(robot.config.get("default_pose", "home"))
        elif action == "pose":
            robot.go_to_pose(cmd["name"])
        elif action == "go_place":
            if not go_named(ctx, cmd["name"]):
                if sound:
                    sound.sad()
            elif sound:
                sound.ack()
        elif action == "remember":
            xyz = ctx.kin.forward(robot.get_current_angles(), "grip")
            if ctx.places.remember(cmd["name"], robot.get_current_angles(),
                                   xyz) and sound:
                sound.ack()
        elif action == "forget":
            if not ctx.places.forget(cmd["name"]):
                if sound:
                    sound.sad()
            elif sound:
                sound.ack()
        elif action == "list_places":
            print(ctx.places.format_list())
        elif action == "move":
            robot.move_joint(cmd["joint"], cmd["angle"])
            if sound:
                sound.ack()
        elif action == "joints":
            robot.move_all(cmd.get("angles") or {})
        elif action == "gripper_open":
            robot.open_gripper()
            if sound:
                sound.ack()
        elif action == "grasp":
            robot.grasp(cmd["object"])
            if sound:
                sound.ack()
        elif action == "grasp_unspecified":
            print("Grasp what? There is no hard 'close' any more - "
                  "say e.g. 'grasp pen'. Objects: "
                  + ", ".join(sorted(robot.config.get("objects", {}))))
            if sound:
                sound.sad()
        elif action == "release":
            if ctx.bench.current_object is not None:
                ctx.bench.release()
            else:
                robot.release()
            if sound:
                sound.ack()
        elif action == "fetch":
            if ctx.bench.fetch(cmd["object"]):
                if sound:
                    sound.happy()
            elif sound:
                sound.sad()
        elif action == "return":
            if ctx.bench.return_item():
                if sound:
                    sound.ack()
            elif sound:
                sound.sad()
        elif action == "hold":
            if ctx.bench.hold():
                if sound:
                    sound.ack()
            elif sound:
                sound.sad()
        elif action == "nudge":
            apply_nudge(ctx, cmd["dx"], cmd["dy"], cmd["dz"])
        elif action == "more":
            delta = ctx.memory.more()
            if delta is None:
                print("Nothing to do more of. Nudge first, e.g. 'down a bit'.")
                if sound:
                    sound.sad()
                return
            apply_nudge(ctx, *delta, remember=False)
        elif action == "less":
            delta = ctx.memory.less()
            if delta is None:
                print("Nothing to reduce. Nudge first.")
                if sound:
                    sound.sad()
                return
            apply_nudge(ctx, *delta, remember=False)
        elif action == "sequence":
            if play_sequence(robot, cmd["name"]):
                if sound:
                    sound.happy()
            elif sound:
                sound.sad()
        elif action == "procedure":
            def dispatch(step_cmd):
                execute(ctx, step_cmd)

            if not play_procedure(robot, cmd["name"], dispatch):
                if sound:
                    sound.sad()
        elif action == "beep":
            if sound:
                sound.play(cmd.get("tune", "happy"))
            else:
                print("No buzzer")
        elif action == "sound":
            if not sound:
                print("No buzzer")
            else:
                sound.set_muted(not cmd.get("on", True))
                if cmd.get("on", True):
                    sound.ack()
        elif action == "volume":
            if not sound:
                print("No buzzer")
            elif "delta" in cmd:
                sound.nudge_volume(float(cmd["delta"]))
                sound.ack()
            elif "level" in cmd:
                level = cmd["level"]
                try:
                    sound.set_volume(float(level))
                    sound.ack()
                except (TypeError, ValueError):
                    if sound.volume_word(level) is not None:
                        sound.ack()
            else:
                sound._report()
        elif action == "status":
            print(robot.status())
            print(ctx.kin.format_xyz(robot.get_current_angles()))
        else:
            print(f"Unknown action: {action}")
            if sound:
                sound.sad()
    except Exception as e:
        # Safe-limit violations, disarmed motion, bad objects: report,
        # beep sad, keep the CLI alive. The arm has not moved (or has
        # moved only as far as the failing command safely allowed).
        print(f"Error: {e}")
        if sound:
            sound.sad()


def parse_cli(raw, ctx):
    """Parse one typed line into a command dict, or None."""
    parts = raw.split()
    if not parts:
        return None
    cmd = parts[0]
    robot = ctx.robot
    procedures = robot.config.get("procedures") or {}
    sequences = robot.config.get("sequences") or {}
    objects = list((robot.config.get("objects") or {}).keys())
    place_words = list((robot.config.get("voice") or {}).get("place_words")
                       or [])
    place_words.extend(ctx.places.names())
    bit_mm = (robot.config.get("voice") or {}).get("bit_mm", 5)

    if cmd in ("quit", "exit"):
        return {"action": "quit"}
    if cmd in ("wake", "arm"):
        return {"action": "wake"}
    if cmd in ("sleep", "disarm"):
        return {"action": "sleep"}
    if cmd in ("stop", "freeze"):
        return {"action": "stop"}
    if cmd == "status":
        return {"action": "status"}
    if cmd == "xyz":
        return {"action": "status"}
    if cmd == "parse":
        text = raw[len("parse"):].strip()
        result = parse_command(text, bit_mm=bit_mm, place_words=place_words,
                               procedures=procedures.keys(), objects=objects)
        print(f"parse({text!r}) -> {result}")
        return None
    if cmd == "beep":
        tune = parts[1] if len(parts) > 1 else "happy"
        return {"action": "beep", "tune": tune}
    if cmd == "sound" and len(parts) > 1 and parts[1] in ("on", "off"):
        return {"action": "sound", "on": parts[1] == "on"}
    if cmd in ("mute", "unmute"):
        return {"action": "sound", "on": cmd == "unmute"}
    if cmd == "volume":
        if len(parts) == 1:
            return {"action": "volume"}
        if parts[1] == "up":
            return {"action": "volume", "delta": 0.1}
        if parts[1] == "down":
            return {"action": "volume", "delta": -0.1}
        return {"action": "volume", "level": parts[1]}
    if cmd == "more":
        return {"action": "more"}
    if cmd == "less":
        return {"action": "less"}
    if cmd == "open":
        return {"action": "gripper_open"}
    if cmd in ("grasp", "grab") and len(parts) > 1:
        return {"action": "grasp", "object": parts[1]}
    if cmd == "release":
        return {"action": "release"}
    if cmd == "fetch" and len(parts) > 1:
        return {"action": "fetch", "object": parts[1]}
    if cmd == "return":
        return {"action": "return"}
    if cmd == "hold":
        return {"action": "hold"}
    if cmd in ("reset", "default"):
        return {"action": "reset"}
    if cmd == "places":
        return {"action": "list_places"}
    if cmd in ("remember", "save") and len(parts) > 1:
        return {"action": "remember", "name": parts[-1]}
    if cmd == "forget" and len(parts) > 1:
        return {"action": "forget", "name": parts[-1]}
    if cmd == "go" and len(parts) > 1:
        return {"action": "go_place", "name": parts[-1]}
    if cmd == "pose" and len(parts) > 1:
        return {"action": "pose", "name": parts[1]}
    if cmd == "sequence" and len(parts) > 1:
        return {"action": "sequence", "name": parts[1]}
    if cmd == "procedure" and len(parts) > 1:
        return {"action": "procedure", "name": parts[1]}
    if cmd in CARTESIAN:
        try:
            mm = float(parts[1]) if len(parts) > 1 else 10.0
        except ValueError:
            print(f"Usage: {cmd} [mm]")
            return None
        dx, dy, dz = (c * mm for c in CARTESIAN[cmd])
        return {"action": "nudge", "dx": dx, "dy": dy, "dz": dz}
    if cmd in robot.poses:
        return {"action": "pose", "name": cmd}
    if cmd in procedures:
        return {"action": "procedure", "name": cmd}
    if cmd in sequences:
        return {"action": "sequence", "name": cmd}
    if ctx.places.get(cmd):
        return {"action": "go_place", "name": cmd}
    if cmd in JOINT_ALIASES and len(parts) == 2:
        try:
            angle = float(parts[1])
        except ValueError:
            print(f"Usage: {cmd} <angle>")
            return None
        return {"action": "move", "joint": JOINT_ALIASES[cmd],
                "angle": angle}

    # Fall back to the voice parser so typed natural phrases work too
    # ("fetch the screwdriver", "forward a bit", ...).
    spoken = parse_command(raw, bit_mm=bit_mm, place_words=place_words,
                           procedures=procedures.keys(), objects=objects)
    if spoken:
        return spoken
    print(f"Unknown command: {raw}   (try 'status' or see README)")
    return None


HELP = __doc__.split("Commands:", 1)[1].split('"""', 1)[0]


def keyboard_loop(ctx):
    print("\nARC_Muse control. ARC is DISARMED - type 'wake' to arm it.")
    print("Commands:" + HELP)
    while True:
        try:
            raw = input("\nARC> ").strip().lower()
        except EOFError:
            raw = "quit"
        if not raw:
            continue
        if raw == "voice":
            voice_loop(ctx)
            continue
        cmd = parse_cli(raw, ctx)
        if cmd is not None:
            if cmd.get("action") == "quit":
                break
            execute(ctx, cmd)
        # One safety pass after every command: grip timeout / current.
        verdict = ctx.robot.check_safety()
        if verdict in ("warn", "ease_off", "current_backoff"):
            print(f"[safety] {verdict}")
            if ctx.sound:
                ctx.sound.warn()


def voice_loop(ctx):
    try:
        from voice_control import VoiceController
        voice = VoiceController(ctx.robot.config)
    except Exception as e:
        print(f"Voice unavailable: {e}")
        return
    print("Voice mode. Say a command ('quit' to rest and exit voice).")
    try:
        while True:
            text = voice.listen_once()
            if not text:
                continue
            cmd = parse_command(
                text, bit_mm=voice.bit_mm, place_words=voice.place_words,
                procedures=voice.procedures, objects=voice.objects)
            if cmd is None:
                if ctx.sound:
                    ctx.sound.sad()
                continue
            if cmd.get("action") == "quit":
                break
            execute(ctx, cmd)
            ctx.robot.check_safety()
    except KeyboardInterrupt:
        print("\nVoice interrupted.")
    finally:
        voice.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="ARC_Muse arm control")
    parser.add_argument("--sim", action="store_true",
                        help="simulation mode: mock servos, no GPIO")
    parser.add_argument("--config", default="config.json",
                        help="config file (default: config.json)")
    args = parser.parse_args(argv)

    robot = Robot(config_path=args.config, sim=args.sim)
    kin = Kinematics(robot.config)
    places = PlaceBook()
    bench = BenchAssistant(robot, places)
    voice_cfg = robot.config.get("voice", {})
    memory = NudgeMemory(
        default_bit=voice_cfg.get("bit_mm", 5),
        min_bit=voice_cfg.get("bit_min_mm", 1),
    )
    sound = ArcBuzzer(robot.config, sim=robot.sim)
    ctx = Context(robot, kin, places, bench, memory, sound)

    print("=" * 54)
    print("ARC_Muse" + ("  [SIMULATION - no real servos]" if robot.sim
                        else ""))
    print("=" * 54)
    print(robot.status())
    print(kin.format_xyz(robot.get_current_angles()))
    print("\nSoftware assumes the arm is physically at REST (folded, as parked).")
    print("If it isn't, move it there by hand (power off) before waking.")
    print("Wake arms it and rises to HOME (basic alert).")

    try:
        keyboard_loop(ctx)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        # Quit path: rest (only if armed - shutdown handles that),
        # then detach, as the GPT version did.
        robot.shutdown()
        sound.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
