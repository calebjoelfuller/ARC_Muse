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
  beep [tune]           ready / heard / understood / done / unsure / ...
  personality <mode>    off / work / alive / lively (bare = report)
  idle [test|bored]     lively idle report / force a test behaviour
  focus / relax         suppress / restore routine personality feedback
  sound on|off          buzzer on/off (mute keeps the volume setting)
  volume [0..1|up|down|quiet|normal|loud|off]   buzzer volume (bare = report)
  status                joint angles + grip xyz (kinematics)
  parse <text>          test the voice parser on a phrase, no motion
  voice                 enter voice mode (needs requirements-voice.txt)
  quit                  rest (if armed), detach, exit
"""

import argparse
import sys
import threading
from time import sleep

from behaviors import NudgeMemory, play_procedure, play_sequence
from bench import BenchAssistant
from feedback import Feedback
from idle import IdlePersonality
from kinematics import Kinematics
from places import PlaceBook
from robot import DisarmedError, Robot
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

    def __init__(self, robot, kin, places, bench, memory, sound,
                 feedback=None, idle=None):
        self.robot = robot
        self.kin = kin
        self.places = places
        self.bench = bench
        self.memory = memory
        self.sound = sound
        self.feedback = feedback or Feedback(sound, robot.config)
        self.idle = idle or IdlePersonality(
            robot, self.feedback, robot.config)
        # Commands and idle personality share one lock: personality
        # never moves the arm while a command is executing.
        self.lock = threading.RLock()


def feedback(ctx, event, force=False):
    """Emit a semantic feedback event through the personality layer."""
    if ctx.feedback is not None:
        return ctx.feedback.event(event, force=force)
    return False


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
    feedback(ctx, "refused" if clamped else "done")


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


def execute(ctx, cmd, nested=False, source="keyboard"):
    """Run one command dict (from the CLI parser or the voice parser)."""
    robot, sound = ctx.robot, ctx.sound
    action = cmd.get("action")
    # Longer or consequential tasks acknowledge acceptance before motion.
    # Short keyboard commands in Work mode acknowledge completion only,
    # to avoid beep fatigue. Voice commands and Lively mode acknowledge
    # acceptance too, so ARC feels responsive before it moves.
    understood_before = {
        "fetch", "return", "hold", "grasp", "release",
        "procedure", "sequence",
    }
    short_motion = {
        "move", "joints", "gripper_open", "nudge", "more", "less",
        "home", "rest", "reset", "pose", "go_place",
        "remember", "forget",
    }
    try:
        if not nested and (
                action in understood_before
                or (action in short_motion and (
                    source == "voice"
                    or ctx.feedback.mode == "lively"))):
            feedback(ctx, "understood")
        if action == "wake":
            robot.arm()
            feedback(ctx, "wake")
        elif action == "sleep":
            robot.sleep()
            feedback(ctx, "sleep")
        elif action == "quit":
            pass  # handled by the loops (they must break)
        elif action == "stop":
            print("Holding position. (Grip timeout still applies.)")
            feedback(ctx, "stopped")
        elif action == "home":
            feedback(ctx, "done" if robot.home() else "refused")
        elif action == "rest":
            feedback(ctx, "done" if robot.rest() else "refused")
        elif action == "reset":
            ok = robot.go_to_pose(robot.config.get("default_pose", "home"))
            feedback(ctx, "done" if ok else "refused")
        elif action == "pose":
            ok = robot.go_to_pose(cmd["name"])
            feedback(ctx, "done" if ok else "refused")
        elif action == "go_place":
            feedback(ctx, "done" if go_named(ctx, cmd["name"]) else "refused")
        elif action == "remember":
            xyz = ctx.kin.forward(robot.get_current_angles(), "grip")
            ok = ctx.places.remember(
                cmd["name"], robot.get_current_angles(), xyz)
            feedback(ctx, "done" if ok else "refused")
        elif action == "forget":
            ok = ctx.places.forget(cmd["name"])
            feedback(ctx, "done" if ok else "refused")
        elif action == "list_places":
            print(ctx.places.format_list())
            feedback(ctx, "understood")
        elif action == "move":
            robot.move_joint(cmd["joint"], cmd["angle"])
            if not nested:
                feedback(ctx, "done")
        elif action == "joints":
            robot.move_all(cmd.get("angles") or {})
            if not nested:
                feedback(ctx, "done")
        elif action == "gripper_open":
            robot.open_gripper()
            if not nested:
                feedback(ctx, "done")
        elif action == "grasp":
            robot.grasp(cmd["object"])
            if not nested:
                feedback(ctx, "done")
        elif action == "grasp_unspecified":
            print("Grasp what? There is no hard 'close' any more - "
                  "say e.g. 'grasp pen'. Objects: "
                  + ", ".join(sorted(robot.config.get("objects", {}))))
            feedback(ctx, "unsure")
        elif action == "release":
            if ctx.bench.current_object is not None:
                ctx.bench.release()
            else:
                robot.release()
            if not nested:
                feedback(ctx, "done")
        elif action == "fetch":
            ok = ctx.bench.fetch(cmd["object"])
            feedback(ctx, "done" if ok else "refused")
        elif action == "return":
            ok = ctx.bench.return_item()
            feedback(ctx, "done" if ok else "refused")
        elif action == "hold":
            ok = ctx.bench.hold()
            feedback(ctx, "done" if ok else "refused")
        elif action == "nudge":
            apply_nudge(ctx, cmd["dx"], cmd["dy"], cmd["dz"])
        elif action == "more":
            delta = ctx.memory.more()
            if delta is None:
                print("Nothing to do more of. Nudge first, e.g. 'down a bit'.")
                feedback(ctx, "refused")
                return
            apply_nudge(ctx, *delta, remember=False)
        elif action == "less":
            delta = ctx.memory.less()
            if delta is None:
                print("Nothing to reduce. Nudge first.")
                feedback(ctx, "refused")
                return
            apply_nudge(ctx, *delta, remember=False)
        elif action == "sequence":
            ok = play_sequence(robot, cmd["name"])
            feedback(ctx, "done" if ok else "refused")
        elif action == "procedure":
            def dispatch(step_cmd):
                execute(ctx, step_cmd, nested=True)

            ok = play_procedure(robot, cmd["name"], dispatch)
            feedback(ctx, "done" if ok else "refused")
        elif action == "beep":
            if sound:
                # Explicit beep requests bypass personality Off/Focus.
                sound.play(cmd.get("tune", "done"))
            else:
                print("No buzzer")
        elif action == "personality":
            mode = cmd.get("mode")
            if mode:
                ctx.feedback.set_mode(mode)
            print(ctx.feedback.report())
            if mode and mode != "off":
                feedback(ctx, "done")
        elif action == "focus":
            ctx.feedback.set_focus(cmd.get("on", True))
            print(ctx.feedback.report())
            if not cmd.get("on", True):
                feedback(ctx, "understood")
        elif action == "idle":
            stage = cmd.get("stage")
            if stage:
                if ctx.idle.perform(stage, force=True):
                    print(ctx.idle.report())
                else:
                    print("Idle behaviour inhibited: needs personality "
                          "lively, armed, empty-handed, near HOME, "
                          "and not focus.")
                    print(ctx.idle.report())
                    feedback(ctx, "refused")
            else:
                print(ctx.idle.report())
                feedback(ctx, "understood")
        elif action == "sound":
            if not sound:
                print("No buzzer")
            else:
                sound.set_muted(not cmd.get("on", True))
                if cmd.get("on", True):
                    feedback(ctx, "understood", force=True)
        elif action == "volume":
            if not sound:
                print("No buzzer")
            elif "delta" in cmd:
                sound.nudge_volume(float(cmd["delta"]))
                feedback(ctx, "understood", force=True)
            elif "level" in cmd:
                level = cmd["level"]
                try:
                    sound.set_volume(float(level))
                    feedback(ctx, "understood", force=True)
                except (TypeError, ValueError):
                    if sound.volume_word(level) is not None:
                        feedback(ctx, "understood", force=True)
                    else:
                        feedback(ctx, "unsure", force=True)
            else:
                sound._report()
        elif action == "status":
            print(robot.status())
            print(ctx.kin.format_xyz(robot.get_current_angles()))
            print(ctx.feedback.report())
            print(ctx.idle.report())
            feedback(ctx, "understood")
        else:
            print(f"Unknown action: {action}")
            feedback(ctx, "unsure")
    except (DisarmedError, ValueError) as e:
        # Understood, but refused by a safety limit, disarmed state or
        # invalid value. Keep the CLI alive.
        print(f"Error: {e}")
        feedback(ctx, "refused")
    except Exception as e:
        # Execution fault: report, signal fault, keep the CLI alive.
        # The arm has not moved (or has moved only as far as the
        # failing command safely allowed).
        print(f"Error: {e}")
        feedback(ctx, "fault")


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
        tune = parts[1] if len(parts) > 1 else "done"
        return {"action": "beep", "tune": tune}
    if cmd == "personality":
        if len(parts) == 1:
            return {"action": "personality"}
        if parts[1] in ("off", "work", "alive", "lively"):
            return {"action": "personality", "mode": parts[1]}
        print("Usage: personality [off|work|alive|lively]")
        return None
    if cmd == "focus":
        return {"action": "focus", "on": True}
    if cmd == "relax":
        return {"action": "focus", "on": False}
    if cmd == "idle":
        if len(parts) == 1:
            return {"action": "idle"}
        if parts[1] == "test":
            return {"action": "idle", "stage": 1}
        if parts[1] == "curious":
            return {"action": "idle", "stage": 2}
        if parts[1] == "bored":
            return {"action": "idle", "stage": 3}
        print("Usage: idle [test|curious|bored]")
        return None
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


def safety_feedback(ctx):
    """Run one safety pass and translate its verdict into an earcon."""
    verdict = ctx.robot.check_safety()
    if verdict == "warn":
        print("[safety] warn")
        feedback(ctx, "holding_reminder")
    elif verdict in ("ease_off", "current_backoff"):
        print(f"[safety] {verdict}")
        feedback(ctx, "fault")
    return verdict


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
        ctx.idle.note_activity()
        if raw == "voice":
            voice_loop(ctx)
            continue
        cmd = parse_cli(raw, ctx)
        with ctx.lock:
            if cmd is not None:
                if cmd.get("action") == "quit":
                    break
                execute(ctx, cmd)
            # One safety pass after every command: grip timeout/current.
            safety_feedback(ctx)
            ctx.idle.note_activity()


def voice_loop(ctx):
    try:
        from voice_control import VoiceController
        voice = VoiceController(ctx.robot.config)
    except Exception as e:
        print(f"Voice unavailable: {e}")
        return
    print("Voice mode. Say a command ('quit' exits voice mode).")
    feedback(ctx, "ready")
    try:
        while True:
            text = voice.listen_once()
            if not text:
                continue
            ctx.idle.note_activity()
            feedback(ctx, "heard")
            cmd = parse_command(
                text, bit_mm=voice.bit_mm, place_words=voice.place_words,
                procedures=voice.procedures, objects=voice.objects)
            if cmd is None:
                feedback(ctx, "unsure")
                continue
            if cmd.get("action") == "quit":
                break
            with ctx.lock:
                execute(ctx, cmd, source="voice")
                safety_feedback(ctx)
                ctx.idle.note_activity()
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
    print(ctx.feedback.report())
    print(ctx.idle.report())
    print("\nSoftware assumes the arm is physically at REST (folded, as parked).")
    print("If it isn't, move it there by hand (power off) before waking.")
    print("Wake arms it and rises to HOME (basic alert).")

    ctx.idle.start(lock=ctx.lock)
    try:
        keyboard_loop(ctx)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        ctx.idle.stop()
        # Quit path: rest (only if armed - shutdown handles that),
        # then detach, as the GPT version did.
        with ctx.lock:
            robot.shutdown()
            sound.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
