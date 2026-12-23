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
  pour [drink]          home, question beep, wait, then pour bottle
  rock on               Back in Black riff + headbang (empty gripper)
  jingle bells          Jingle Bells chorus + wrist nods (empty gripper)
  procedure <name>      take / give / ...
  beep [tune]           ready / heard / understood / done / unsure / ...
  personality <mode>    off / work / alive / lively (bare = report)
  motion [mode]         full / smooth (bare = report)
  motion speed|accel|decel <value>   tune S-curve limits at runtime
  stop                  hold position (Ctrl-C once also stops motion)
  idle [test|bored]     lively idle report / force a test behaviour
  focus / relax         suppress / restore routine personality feedback
  sound on|off          buzzer on/off (mute keeps the volume setting)
  volume [0..1|up|down|quiet|normal|loud|off]   buzzer volume (bare = report)
  status                joint angles + grip xyz (kinematics)
  help                  show this command list again
  parse <text>          test the voice parser on a phrase, no motion
  voice [on|off|status] background voice alongside typed commands
  voice test            microphone diagnostic, no motion
  voice devices         list microphone input devices
  voice setup           find/download the Vosk speech model
  photo / camera test   capture one webcam still
  quit                  rest (if armed), detach, exit
"""

import argparse
import queue
import signal
import sys
import threading
import time
from time import sleep

from behaviors import NudgeMemory, play_procedure, play_sequence
from bench import BenchAssistant
from camera import capture_photo, list_cameras
from feedback import Feedback
from idle import IdlePersonality
from kinematics import Kinematics
from places import PlaceBook
from robot import DisarmedError, MotionStoppedError, Robot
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


def rock_on(ctx):
    """Two-bar 92 BPM riff cycle: piezo riff plus synchronised headbang.

    Refuses while holding anything -- ARC has poured the drink, not
    volunteered to redecorate the room with it. Restores the exact
    starting shoulder/elbow/wrist-pitch pose afterwards.
    """
    robot = ctx.robot
    if robot.holding_object is not None:
        print("Rock on refused: put the drink down first.")
        return False
    saved = robot.get_current_angles()
    pitch = saved["wrist_pitch"]
    # Subtle: wrist-pitch nods only, with one elbow dip on the first
    # note for a little body English, then back to pitch alone.
    first_down = {"wrist_pitch": pitch + 12, "elbow": saved["elbow"] + 5}
    first_up = {"wrist_pitch": pitch - 6, "elbow": saved["elbow"]}
    down = {"wrist_pitch": pitch + 12}
    up = {"wrist_pitch": pitch - 6}
    # Note-timed choreography (seconds from riff start). Nods land on
    # E, then each D and A hit (.._ groups); during the final fill
    # the gripper opens/closes twice, one move per quarter-note span.
    timeline = [
        (0.000, first_down, 0.22),   # E
        (0.450, first_up, 0.30),
        (0.978, down, 0.13),   # D .
        (1.141, up, 0.13),     # D .
        (1.304, down, 0.30),   # D ___
        (1.854, up, 0.30),
        (2.282, down, 0.13),   # A .
        (2.445, up, 0.13),     # A .
        (2.608, down, 0.30),   # A ___
        (3.158, up, 0.30),
        (3.973, {"gripper": -50}, 0.25),  # fill: open
        (4.259, {"gripper": -8}, 0.25),   # close
        (4.545, {"gripper": -50}, 0.25),  # open
        (4.831, {"gripper": -8}, 0.25),   # close
    ]
    sound_thread = None
    if ctx.sound is not None:
        sound_thread = threading.Thread(
            target=ctx.sound.play, args=("back_in_black_riff",),
            daemon=True, name="arc-rock-on")
        sound_thread.start()
    print("Rock on.")
    start = time.monotonic()
    try:
        for at_s, targets, duration in timeline:
            robot.check_stop()
            remaining = start + at_s - time.monotonic()
            if remaining > 0:
                robot._sleep(remaining)
            robot.move_all(
                targets, duration=duration, quiet=True, profile="smooth")
        robot.move_all(
            {joint: saved[joint]
             for joint in ("shoulder", "elbow", "wrist_pitch", "gripper")},
            duration=0.35, quiet=True, profile="smooth")
    except Exception:
        if ctx.sound is not None and hasattr(ctx.sound, "stop"):
            ctx.sound.stop()
        raise
    if sound_thread is not None:
        sound_thread.join(timeout=0.5)
    return True


def jingle_bells(ctx):
    """Jingle Bells chorus opening with subtle wrist-pitch nods.

    Refuses while holding anything and restores the exact starting
    wrist-pitch pose afterwards.
    """
    robot = ctx.robot
    if robot.holding_object is not None:
        print("Jingle bells refused: put the drink down first.")
        return False
    saved = robot.get_current_angles()
    pitch = saved["wrist_pitch"]
    down = {"wrist_pitch": pitch + 10}
    up = {"wrist_pitch": pitch - 5}
    # Note onsets from the approved preview. Each note gets a small
    # dip; longer notes rise again before the next phrase.
    timeline = [
        (0.000, down, 0.18),
        (0.310, up, 0.18),
        (0.620, down, 0.25),
        (1.000, up, 0.20),
        (1.250, down, 0.18),
        (1.560, up, 0.18),
        (1.870, down, 0.25),
        (2.250, up, 0.20),
        (2.500, down, 0.18),
        (2.810, up, 0.18),
        (3.120, down, 0.25),
        (3.590, up, 0.12),
        (3.750, down, 0.30),
        (4.400, up, 0.30),
    ]
    sound_thread = None
    print("Jingle bells.")
    if ctx.sound is not None:
        sound_thread = threading.Thread(
            target=ctx.sound.play, args=("jingle_bells",),
            daemon=True, name="arc-jingle-bells")
        sound_thread.start()
    start = time.monotonic()
    try:
        for at_s, targets, duration in timeline:
            robot.check_stop()
            remaining = start + at_s - time.monotonic()
            if remaining > 0:
                robot._sleep(remaining)
            robot.move_all(
                targets, duration=duration, quiet=True, profile="smooth")
        remaining = start + 4.990 - time.monotonic()
        if remaining > 0:
            robot._sleep(remaining)
        robot.move_all(
            {"wrist_pitch": saved["wrist_pitch"]},
            duration=0.35, quiet=True, profile="smooth")
    except Exception:
        if ctx.sound is not None and hasattr(ctx.sound, "stop"):
            ctx.sound.stop()
        raise
    if sound_thread is not None:
        sound_thread.join(timeout=0.5)
    return True


def pour_drink(ctx):
    """Pour from HOME, never from wherever the bottle was grabbed.

    If the grip had eased off for safety, re-grip the bottle at its
    calibrated angle first. Then return to HOME (preserving the grip),
    beep a question, and wait so Caleb can put a glass underneath.
    """
    robot = ctx.robot
    if robot.holding_object != "shochu_bottle":
        print("Pour refused: ARC is not holding the bottle.")
        return False
    pour = robot.config.get("pour") or {}
    roll = float(pour.get("roll_deg", 90))
    tilt_s = float(pour.get("tilt_s", 2.0))
    hold_s = float(pour.get("hold_s", 2.0))
    return_s = float(pour.get("return_s", 2.0))
    ready_wait_s = float(pour.get("ready_wait_s", 2.0))

    if robot.grip_eased:
        print("Grip had eased off; re-gripping the bottle first.")
        robot.grasp("shochu_bottle")

    home = robot.poses.get("home") or {}
    angles = robot.get_current_angles()
    away_from_home = any(
        abs(angles.get(joint, 0.0) - float(target)) > 2.0
        for joint, target in home.items() if joint != "gripper")
    if away_from_home:
        print("Not pouring over there. Home first.")
    # go_to_pose preserves the gripper angle while holding an object.
    if not robot.home():
        return False

    print("Glass ready? Pouring shortly.")
    if ctx.sound is not None:
        ctx.sound.play("question")
    waited = 0.0
    while waited < ready_wait_s:
        robot.check_stop()
        step = min(0.05, ready_wait_s - waited)
        robot._sleep(step)
        waited += step
    robot.check_stop()

    start_roll = robot.get_current_angles().get("wrist_roll", 0.0)
    print(f"Pouring: wrist_roll -> {roll:.0f} deg")
    robot.move_all(
        {"wrist_roll": roll}, duration=tilt_s, profile="smooth")
    robot._sleep(hold_s)
    robot.move_all(
        {"wrist_roll": start_roll}, duration=return_s,
        profile="smooth")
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
        "procedure", "sequence", "pour", "rock_on", "jingle_bells",
    }
    short_motion = {
        "move", "joints", "gripper_open", "nudge", "more", "less",
        "home", "rest", "reset", "pose", "go_place",
        "remember", "forget",
    }
    try:
        if not nested and action != "stop":
            # A fresh top-level command supersedes an earlier stop
            # request made while ARC was idle.
            robot.clear_stop()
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
            robot.request_stop()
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
        elif action == "fetch_unspecified":
            print("Fetch what? Say e.g. 'fetch bottle'. Objects: "
                  + ", ".join(sorted(robot.config.get("objects", {}))))
            feedback(ctx, "unsure")
        elif action == "pour":
            ok = pour_drink(ctx)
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
        elif action == "rock_on":
            ok = rock_on(ctx)
            feedback(ctx, "done" if ok else "refused")
        elif action == "jingle_bells":
            ok = jingle_bells(ctx)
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
        elif action == "motion":
            profile = cmd.get("profile")
            if profile:
                robot.set_motion_profile(profile)
            if cmd.get("limit"):
                robot.set_motion_limits(**{cmd["limit"]: cmd["value"]})
            print(robot.motion_report())
            if profile or cmd.get("limit"):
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
        elif action == "help":
            print("Commands:" + HELP)
            feedback(ctx, "understood")
        elif action == "photo":
            path = capture_photo(robot.config)
            print(f"Photo saved: {path}")
            cameras = list_cameras()
            if cameras:
                print(f"Camera devices: {', '.join(cameras)}")
            feedback(ctx, "done")
        elif action in ("confirm", "cancel"):
            print("Nothing is waiting for confirmation.")
            feedback(ctx, "unsure")
        elif action == "status":
            print(robot.status())
            print(ctx.kin.format_xyz(robot.get_current_angles()))
            print(ctx.feedback.report())
            print(ctx.idle.report())
            feedback(ctx, "understood")
        else:
            print(f"Unknown action: {action}")
            feedback(ctx, "unsure")
    except MotionStoppedError as e:
        print(str(e))
        feedback(ctx, "stopped")
        robot.clear_stop()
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
    if cmd in ("help", "?"):
        return {"action": "help"}
    if raw == "rock on":
        return {"action": "rock_on"}
    if raw == "jingle bells":
        return {"action": "jingle_bells"}
    if raw in ("pour", "pour drink", "pour me a drink"):
        return {"action": "pour"}
    if cmd == "photo" or raw == "camera test":
        return {"action": "photo"}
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
    if cmd == "motion":
        if len(parts) == 1:
            return {"action": "motion"}
        if parts[1] in ("full", "smooth", "raw", "power",
                        "scurve", "sine", "smootherstep"):
            return {"action": "motion", "profile": parts[1]}
        limits = {
            "speed": "max_velocity",
            "accel": "max_acceleration",
            "decel": "max_deceleration",
        }
        if parts[1] in limits and len(parts) == 3:
            try:
                return {
                    "action": "motion",
                    "limit": limits[parts[1]],
                    "value": float(parts[2]),
                }
            except ValueError:
                pass
        print("Usage: motion [full|smooth|"
              "speed <deg/s>|accel <deg/s^2>|decel <deg/s^2>]")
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


class SafetyMonitor:
    """Background grip-timeout/current checks.

    Without this, the 45s warn / 60s ease-off only happened when Caleb
    typed another command. Holding an object while doing nothing is
    exactly when the backup fuse matters.
    """

    def __init__(self, ctx, interval_s=1.0):
        self.ctx = ctx
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread = None

    def check_once(self):
        with self.ctx.lock:
            return safety_feedback(self.ctx)

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="arc-safety-monitor")
        self._thread.start()
        return self._thread

    def _run(self):
        while not self._stop.wait(self.interval_s):
            try:
                self.check_once()
            except Exception as e:
                print(f"[safety] monitor error: {e}")

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


class VoiceService:
    """Background voice listener that coexists with typed commands.

    The listener thread only recognises/parses. Ordinary commands go
    through a queue to one executor thread, serialised with typed
    commands by ctx.lock. "Stop" bypasses the queue and requests a
    cooperative motion stop immediately, so it can interrupt a move
    already executing. Spoken "quit"/"voice off" turns voice off;
    it does not shut ARC down.
    """

    def __init__(self, ctx, controller_factory=None, on_command_done=None):
        self.ctx = ctx
        self.controller_factory = controller_factory
        self.on_command_done = on_command_done
        self.voice = None
        self._stop = threading.Event()
        self._queue = queue.Queue()
        self._listener = None
        self._executor = None
        self._closed = True
        self._epoch = 0

    @property
    def running(self):
        return self._listener is not None and self._listener.is_alive()

    def start(self):
        if self.running:
            return False
        if self.controller_factory is None:
            from voice_control import VoiceController
            self.voice = VoiceController(self.ctx.robot.config)
        else:
            self.voice = self.controller_factory()
        self._stop.clear()
        self._queue = queue.Queue()
        self._closed = False
        self._executor = threading.Thread(
            target=self._execute_loop, daemon=True,
            name="arc-voice-executor")
        self._listener = threading.Thread(
            target=self._listen_loop, daemon=True,
            name="arc-voice-listener")
        self._executor.start()
        self._listener.start()
        feedback(self.ctx, "ready")
        return True

    def stop(self):
        if self.voice is None:
            return False
        self._stop.set()
        self._queue.put(None)
        current = threading.current_thread()
        for thread in (self._listener, self._executor):
            if thread is not None and thread is not current:
                thread.join(timeout=2.0)
        self._close_voice()
        return True

    def _close_voice(self):
        if self.voice is not None and not self._closed:
            self._closed = True
            try:
                self.voice.close()
            except Exception:
                pass

    def _listen_loop(self):
        try:
            while not self._stop.is_set():
                heard = self.voice.listen_result(
                    stop_event=self._stop)
                text = heard.get("text") if heard else None
                if not text:
                    continue
                self.ctx.idle.note_activity()
                feedback(self.ctx, "heard")
                cmd = parse_command(
                    text, bit_mm=self.voice.bit_mm,
                    place_words=self.voice.place_words,
                    procedures=self.voice.procedures,
                    objects=self.voice.objects)
                if cmd is None:
                    feedback(self.ctx, "unsure")
                    continue
                action = cmd.get("action")
                if action == "stop":
                    # Deliberately bypass the command queue/lock.
                    # The epoch also cancels voice commands still queued.
                    self._epoch += 1
                    self.ctx.robot.request_stop()
                    print("\n[voice] Stop requested.")
                    feedback(self.ctx, "stopped")
                    continue
                if action in ("quit", "voice_off"):
                    print("\n[voice] Voice off. Typed commands still work.")
                    break
                self._queue.put((self._epoch, cmd))
        except Exception as e:
            if not self._stop.is_set():
                print(f"\n[voice] Listener stopped: {e}")
        finally:
            self._stop.set()
            self._queue.put(None)
            self._close_voice()

    def _execute_loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            epoch, cmd = item
            if epoch != self._epoch:
                if self.on_command_done is not None:
                    self.on_command_done()
                continue
            try:
                with self.ctx.lock:
                    execute(self.ctx, cmd, source="voice")
                    safety_feedback(self.ctx)
                    self.ctx.idle.note_activity()
            except Exception as e:
                print(f"\n[voice] Command failed: {e}")
            finally:
                if self.on_command_done is not None:
                    self.on_command_done()


def keyboard_loop(ctx):
    print("\nARC_Muse control. ARC is DISARMED - type 'wake' to arm it.")
    print("Commands:" + HELP)
    voice_service = VoiceService(
        ctx,
        on_command_done=lambda: print("\nARC> ", end="", flush=True))
    while True:
        try:
            raw = input("\nARC> ").strip().lower()
        except EOFError:
            raw = "quit"
        if not raw:
            continue
        ctx.idle.note_activity()
        if raw in ("voice", "voice on"):
            if voice_service.running:
                print("Voice is already on. Typed commands still work; "
                      "say 'voice off' or type 'voice off' to stop it.")
            else:
                try:
                    voice_service.start()
                    print("Voice on. Speak commands or type them; "
                          "'voice off' stops listening.")
                except Exception as e:
                    print(f"Voice unavailable: {e}")
            continue
        if raw == "voice off":
            print("Voice off." if voice_service.stop()
                  else "Voice is already off.")
            continue
        if raw == "voice status":
            print("Voice: on" if voice_service.running else "Voice: off")
            continue
        if raw == "voice test":
            if voice_service.running:
                print("Voice is already on; type 'voice off' before "
                      "running the diagnostic.")
            else:
                voice_loop(ctx, diagnostic=True)
            continue
        if raw == "voice setup":
            try:
                from voice_control import setup_voice_model
                path = setup_voice_model(ctx.robot.config)
                print(f"Voice model ready: {path}")
                print("Now run: voice test")
            except Exception as e:
                print(f"Voice setup failed: {e}")
            continue
        if raw == "voice devices":
            try:
                from voice_control import list_input_devices
                devices = list_input_devices()
                if devices:
                    for device in devices:
                        print(
                            f"{device['index']}: {device['name']} "
                            f"({device['channels']} ch, "
                            f"{device['sample_rate']} Hz)")
                else:
                    print("No microphone input devices found.")
            except Exception as e:
                print(f"Voice devices unavailable: {e}")
            continue
        cmd = parse_cli(raw, ctx)
        with ctx.lock:
            if cmd is not None:
                if cmd.get("action") == "quit":
                    voice_service.stop()
                    break
                execute(ctx, cmd)
            # One safety pass after every command: grip timeout/current.
            safety_feedback(ctx)
            ctx.idle.note_activity()


def voice_loop(ctx, diagnostic=False):
    try:
        from voice_control import VoiceController
        voice = VoiceController(ctx.robot.config)
    except Exception as e:
        print(f"Voice unavailable: {e}")
        return
    if diagnostic:
        print("Voice test: no motion will run. "
              "Say commands, then 'quit' to exit.")
    else:
        print("Voice mode. Speak a command... ('quit' exits voice mode).")
    feedback(ctx, "ready")
    try:
        while True:
            heard = voice.listen_result()
            text = heard.get("text")
            if diagnostic:
                confidence = heard.get("confidence")
                confidence_text = (
                    f"{confidence:.2f}" if confidence is not None
                    else "n/a")
                min_confidence = heard.get("min_confidence")
                if min_confidence is not None:
                    confidence_text += f" (min {min_confidence:.2f})"
                print(
                    f"Mic level {heard.get('level_dbfs', -90):.0f} dBFS, "
                    f"peak {heard.get('peak_dbfs', -90):.0f} dBFS, "
                    f"confidence {confidence_text}")
            if not text:
                if diagnostic:
                    print("No phrase recognised.")
                    feedback(ctx, "unsure")
                continue
            ctx.idle.note_activity()
            feedback(ctx, "heard")
            cmd = parse_command(
                text, bit_mm=voice.bit_mm, place_words=voice.place_words,
                procedures=voice.procedures, objects=voice.objects)
            if diagnostic:
                print(f"Parsed: {cmd}")
            if cmd is None:
                feedback(ctx, "unsure")
                continue
            if cmd.get("action") == "quit":
                break
            if diagnostic:
                continue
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

    # Ctrl-C once = cooperative stop/hold. Ctrl-C twice quickly =
    # interrupt the program, whose shutdown path then rests/detaches.
    last_interrupt = [0.0]

    def handle_interrupt(signum, frame):
        now = time.monotonic()
        if now - last_interrupt[0] < 2.0:
            raise KeyboardInterrupt
        last_interrupt[0] = now
        robot.request_stop()
        print("\nStop requested - ARC will hold position. "
              "Type 'quit' to rest and exit, or Ctrl-C again to interrupt.")

    signal.signal(signal.SIGINT, handle_interrupt)

    safety_monitor = SafetyMonitor(ctx)
    ctx.idle.start(lock=ctx.lock)
    safety_monitor.start()
    try:
        keyboard_loop(ctx)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        robot.clear_stop()
    finally:
        safety_monitor.stop()
        ctx.idle.stop()
        # Quit path: rest (only if armed - shutdown handles that),
        # then detach, as the GPT version did.
        with ctx.lock:
            robot.shutdown()
            sound.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
