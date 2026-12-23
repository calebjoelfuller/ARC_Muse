"""ARC_Muse test suite - all in simulation mode, no GPIO required."""

import copy
import random

import numpy as np
import pytest

from feedback import EVENT_TUNES, LIVELY_EVENT_TUNES, Feedback
from idle import IdlePersonality
from kinematics import Kinematics
from main import Context, SafetyMonitor, VoiceService, execute, parse_cli
from robot import MotionStoppedError, Robot, motion_ease, validate_config
from safety import DisarmedError
from sounds import ArcBuzzer
from voice_control import (
    _is_valid_model, _result_confidence, resolve_model_path,
    setup_voice_model)
from voice_parser import build_grammar, parse_command

EXPECTED_GPIO = {
    "base": 23,
    "shoulder": 18,
    "elbow": 24,
    "wrist_pitch": 17,
    "wrist_roll": 27,
    "gripper": 22,
}

EXPECTED_LIMITS = {
    "base": (-90, 90),
    "shoulder": (-67, 65),
    "elbow": (-90, 87),
    "wrist_pitch": (-90, 28),
    "wrist_roll": (-90, 90),
    "gripper": (-58, 30),
}


# -- config / hardware truth ------------------------------------------


def test_config_gpio_map_matches_real_arm(config):
    pins = {name: cfg["pin"] for name, cfg in config["joints"].items()}
    assert pins == EXPECTED_GPIO
    assert config["buzzer"]["pin"] == 25


def test_config_limits_match_real_arm(config):
    for name, (lo, hi) in EXPECTED_LIMITS.items():
        cfg = config["joints"][name]
        assert (cfg["min_angle"], cfg["max_angle"]) == (lo, hi), name
    for cfg in config["joints"].values():
        assert cfg["min_pw"] == 0.0005
        assert cfg["max_pw"] == 0.0025


def test_robot_starts_disarmed_and_at_rest(robot):
    # Caleb (2026-12-12): the arm is parked folded at REST, so startup
    # assumes REST - no motion, not armed.
    assert robot.armed is False
    angles = robot.get_current_angles()
    assert angles["shoulder"] == -64  # rest, unmoved
    assert angles["elbow"] == -76


def test_no_servo_pulses_until_wake(robot):
    # First real run bug (2026-12-12): gpiozero AngularServo defaults to
    # initial_angle=0 and pulses immediately, so the arm jumped to the
    # 0 deg inverse-L on startup. Servos must start detached and silent;
    # the first commanded angle comes from wake's ramp, starting at REST.
    for joint in robot.joints.values():
        assert joint.servo.detached is True
        assert joint.servo.history == []
    robot.arm()
    shoulder_history = robot.joints["shoulder"].servo.history
    assert shoulder_history[0] == pytest.approx(-64, abs=2)  # starts at rest
    assert shoulder_history[-1] == -30  # ends at home


def test_wake_rises_to_home_alert(robot):
    # Wake is the activation: arm + rise to HOME (basic alert).
    robot.arm()
    assert robot.armed is True
    angles = robot.get_current_angles()
    assert angles["shoulder"] == -30  # home: shoulder angled back
    assert angles["elbow"] == -30     # home: forearm straight out


def test_sleep_returns_to_rest(armed_robot):
    armed_robot.move_joint("shoulder", -20)
    armed_robot.sleep()
    assert armed_robot.armed is False
    angles = armed_robot.get_current_angles()
    assert angles["shoulder"] == -64  # back at rest, folded
    assert angles["elbow"] == -76


# -- safe limits raise, never clamp -------------------------------------


def test_safe_limit_violation_raises(armed_robot):
    with pytest.raises(ValueError):
        armed_robot.move_joint("shoulder", 100)
    with pytest.raises(ValueError):
        armed_robot.move_joint("wrist_pitch", 29)  # limit is 28
    with pytest.raises(ValueError):
        armed_robot.move_joint("gripper", -70)


def test_move_all_validates_before_moving(armed_robot):
    before = armed_robot.get_current_angles()
    with pytest.raises(ValueError):
        armed_robot.move_all({"base": 10, "shoulder": 999})
    # Atomic failure: base must NOT have moved on its own.
    assert armed_robot.get_current_angles() == before


def test_ramped_move_lands_on_target(armed_robot):
    armed_robot.move_joint("base", 30)
    assert armed_robot.get_current_angles()["base"] == 30
    servo = armed_robot.joints["base"].servo
    # Ramped = the servo saw intermediate angles, not one jump.
    assert len(servo.history) > 2
    assert servo.history[-1] == 30


def test_smooth_profile_is_monotonic_and_lands_exactly():
    values = [
        motion_ease("smooth", elapsed, 1.0, 0.302, 0.349)
        for elapsed in [i / 50 for i in range(51)]
    ]
    assert values[0] == 0
    assert values[-1] == 1
    assert all(b >= a for a, b in zip(values, values[1:]))
    # Old A/B names are aliases for Smooth, not separate modes.
    assert motion_ease("scurve", 0.5, 1.0, 0.302, 0.349) == \
        motion_ease("smooth", 0.5, 1.0, 0.302, 0.349)


def test_smooth_plan_has_noticeable_acceleration_and_deceleration(
        armed_robot):
    duration, accel_time, decel_time = armed_robot._motion_plan(
        60, profile="smooth")
    # Caleb found the first S-curve barely distinguishable from raw.
    # Smooth is now slower, with roughly a third of a second spent
    # accelerating and a third decelerating on a 60-degree move.
    assert 0.65 < duration < 0.85
    assert accel_time == pytest.approx(0.302, abs=0.01)
    assert decel_time == pytest.approx(0.349, abs=0.01)

    short_duration, short_accel, short_decel = armed_robot._motion_plan(
        10, profile="smooth")
    assert short_duration < duration
    assert short_accel < accel_time
    assert short_decel < decel_time


def test_full_motion_sends_target_straight_to_servo(armed_robot):
    assert armed_robot.motion_profile == "smooth"
    armed_robot.set_motion_profile("full")
    servo = armed_robot.joints["base"].servo
    before = len(servo.history)
    armed_robot.move_joint("base", 20)
    assert armed_robot.get_current_angles()["base"] == 20
    assert servo.history[before:] == [20]
    assert armed_robot.last_motion_stats["duration_s"] == 0
    # Explicit-duration moves (wake/sleep/idle/gripper) stay Smooth.
    armed_robot.move_joint("base", 0, duration=0.8)
    assert len(servo.history) > before + 10
    assert armed_robot.last_motion_stats["profile"] == "smooth"
    with pytest.raises(ValueError):
        armed_robot.set_motion_profile("teleport")


def test_motion_limits_can_be_tuned_at_runtime(armed_robot):
    armed_robot.set_motion_limits(
        max_velocity=180, max_acceleration=1200,
        max_deceleration=1600)
    assert armed_robot.max_velocity == 180
    assert armed_robot.accel_time == pytest.approx(
        1.512 * 180 / 1200)
    assert "180 deg/s" in armed_robot.motion_report()
    with pytest.raises(ValueError):
        armed_robot.set_motion_limits(max_velocity=9999)


def test_cooperative_stop_holds_position_mid_move(armed_robot):
    servo = armed_robot.joints["base"].servo
    original_setter = type(servo).angle.fset
    calls = {"count": 0}

    def stopping_setter(self, value):
        original_setter(self, value)
        calls["count"] += 1
        if calls["count"] == 6:
            armed_robot.request_stop()

    type(servo).angle = property(type(servo).angle.fget, stopping_setter)
    try:
        with pytest.raises(MotionStoppedError):
            armed_robot.move_joint("base", 60)
    finally:
        type(servo).angle = property(
            type(servo).angle.fget, original_setter)

    assert 0 < armed_robot.get_current_angles()["base"] < 60
    assert armed_robot.last_motion_stats["stopped"] is True
    armed_robot.clear_stop()
    armed_robot.move_joint("base", 10)
    assert armed_robot.get_current_angles()["base"] == 10


def test_config_validation_rejects_duplicate_pins_and_bad_poses(config):
    bad = copy.deepcopy(config)
    bad["joints"]["elbow"]["pin"] = bad["joints"]["shoulder"]["pin"]
    with pytest.raises(ValueError, match="share GPIO"):
        validate_config(bad)

    bad = copy.deepcopy(config)
    bad["poses"]["home"]["shoulder"] = 999
    with pytest.raises(ValueError, match="outside"):
        validate_config(bad)


# -- arm / disarm ---------------------------------------------------------


def test_disarmed_motion_refused(robot):
    with pytest.raises(DisarmedError):
        robot.move_joint("base", 10)
    with pytest.raises(DisarmedError):
        robot.go_to_pose("home")
    with pytest.raises(DisarmedError):
        robot.grasp("pen")
    with pytest.raises(DisarmedError):
        robot.open_gripper()


def test_sleep_disarms_again(armed_robot):
    armed_robot.disarm()
    with pytest.raises(DisarmedError):
        armed_robot.move_joint("base", 10)


# -- gripper: per-object grasp, never the old hard close -------------------


def test_no_hard_close_preset_in_config(config):
    presets = config.get("gripper_presets", {})
    assert "close" not in presets
    # The ARC_Grok burnout preset must not exist anywhere in objects:
    for name, obj in config["objects"].items():
        assert obj["grasp_angle"] <= 0, name
        assert obj["grasp_angle"] != 20, name


def test_grasp_never_exceeds_object_angle(armed_robot):
    for name, obj in armed_robot.config["objects"].items():
        armed_robot.open_gripper()
        armed_robot.joints["gripper"].servo.history.clear()
        final = armed_robot.grasp(name)
        target = obj["grasp_angle"]
        assert final == target
        assert final <= 0  # never past loosely closed
        history = armed_robot.joints["gripper"].servo.history
        assert max(history) <= target
        assert 20 not in history


def test_grasp_steps_in_small_increments(armed_robot):
    armed_robot.open_gripper()
    servo = armed_robot.joints["gripper"].servo
    servo.history.clear()
    armed_robot.grasp("screwdriver")  # from -58 to -10
    steps = servo.history
    assert len(steps) > 3  # stepped, not one jump
    diffs = [b - a for a, b in zip([-58] + steps[:-1], steps)]
    # Gentle S-curve samples, not 4-degree target jumps.
    assert all(0 <= d <= 2.0 for d in diffs)
    assert any(d > 0 for d in diffs)


def test_grasp_refuses_angle_past_loosely_closed(robot):
    cfg = copy.deepcopy(robot.config)
    cfg["objects"]["pen"]["grasp_angle"] = 20  # the old ARC_Grok close
    # Config validation now refuses this before any servo is created.
    with pytest.raises(ValueError):
        Robot(config=cfg, sim=True)


# -- grip hold timeout ------------------------------------------------------


def test_hold_timeout_warns_then_eases_off(armed_robot, clock, config):
    # Shorten the thresholds via the fake clock instead: grasp at t0,
    # then jump the clock past warn (45s) and release (60s) defaults.
    armed_robot.grasp("pen")
    start_angle = armed_robot.get_current_angles()["gripper"]

    clock.advance(50)  # past warn, before release
    assert armed_robot.check_safety() == "warn"
    assert armed_robot.get_current_angles()["gripper"] == start_angle

    clock.advance(20)  # 70s total: past release
    assert armed_robot.check_safety() == "ease_off"
    eased = armed_robot.get_current_angles()["gripper"]
    assert eased == start_angle - config["safety"]["grip_ease_off_deg"]
    # Easing off is not releasing: still holding, just more gently,
    # and the safety clock restarts so it does not immediately repeat.
    assert armed_robot.holding_object == "pen"
    assert armed_robot.grip_eased
    assert armed_robot.check_safety() is None


def test_hold_timeout_with_short_config_values(config, clock):
    cfg = copy.deepcopy(config)
    cfg["safety"]["grip_warn_s"] = 0.2
    cfg["safety"]["grip_release_s"] = 0.4
    r = Robot(config=cfg, sim=True, clock=clock)
    r.arm()
    r.grasp("pen")
    clock.advance(0.25)
    assert r.check_safety() == "warn"
    clock.advance(0.25)
    assert r.check_safety() == "ease_off"


def test_open_gripper_ends_hold(armed_robot, clock):
    armed_robot.grasp("pen")
    armed_robot.open_gripper()
    clock.advance(3600)
    assert armed_robot.check_safety() is None


# -- current sensor stub ------------------------------------------------------


class _FakeReader:
    def __init__(self, ma):
        self._ma = ma

    def read_current_ma(self):
        return self._ma


def test_current_sensor_disabled_by_default(robot):
    # No INA219 fitted: reading is None and safety check is a no-op.
    assert robot.current_reader.read_current_ma() is None
    assert robot.check_safety() is None


def test_current_over_threshold_backs_off(config, clock):
    cfg = copy.deepcopy(config)
    cfg["safety"]["current_sensor"]["enabled"] = True
    r = Robot(config=cfg, sim=True, clock=clock,
              current_reader=_FakeReader(1500))  # threshold is 800 mA
    r.arm()
    r.grasp("screwdriver")
    before = r.get_current_angles()["gripper"]
    assert r.check_safety() == "current_backoff"
    after = r.get_current_angles()["gripper"]
    assert after == before - cfg["safety"]["grip_backoff_deg"]


# -- kinematics -----------------------------------------------------------------


def test_forward_kinematics_home_pose(config):
    kin = Kinematics(config)
    grip = kin.forward(config["poses"]["home"], "grip")
    x, y, z = (float(v) for v in grip)
    # Sane values: roughly in front (x>0), centred (y~0), above the
    # base top and within the arm's total reach (~365 mm of links).
    assert x > 0
    assert abs(y) < 1e-6
    assert 15 < z < 434
    assert np.linalg.norm(grip) < 500


def test_cartesian_step_reduces_error(config):
    kin = Kinematics(config)
    angles = dict(config["poses"]["home"])
    q, reached, target, error, clamped = kin.cartesian_step(
        angles, 10, 0, 0)
    start_error = float(np.linalg.norm(
        target - kin.forward(angles, "grip")))
    assert start_error == pytest.approx(10.0, abs=0.01)
    assert error < start_error
    assert error < 2.0
    for name, angle in q.items():
        lo, hi = kin.limits[name]
        assert lo <= angle <= hi


# -- voice parser -----------------------------------------------------------------


def _parse(text, config):
    return parse_command(
        text,
        place_words=config["voice"]["place_words"],
        procedures=config["procedures"].keys(),
        objects=config["objects"].keys(),
    )


def test_parse_fetch(config):
    assert _parse("fetch screwdriver", config) == {
        "action": "fetch", "object": "screwdriver"}
    assert _parse("fetch the pen", config) == {
        "action": "fetch", "object": "pen"}
    assert _parse("fetch parts cup", config) == {
        "action": "fetch", "object": "parts_cup"}


def test_parse_open_and_close(config):
    assert _parse("open", config) == {"action": "gripper_open"}
    assert _parse("open gripper", config) == {"action": "gripper_open"}
    # "close" must NOT produce a hard-close command any more.
    result = _parse("close", config)
    assert result == {"action": "grasp_unspecified"}
    assert _parse("grasp pen", config) == {
        "action": "grasp", "object": "pen"}


def test_parse_nudge(config):
    result = _parse("forward a bit", config)
    assert result == {"action": "nudge", "dx": 5, "dy": 0, "dz": 0}
    result = _parse("up one centimetre", config)
    assert result == {"action": "nudge", "dx": 0, "dy": 0, "dz": 10}
    result = _parse("left a bit", config)
    assert result == {"action": "nudge", "dx": 0, "dy": 5, "dz": 0}


def test_parse_misc_phrases(config):
    assert _parse("wake", config) == {"action": "wake"}
    assert _parse("sleep", config) == {"action": "sleep"}
    assert _parse("return", config) == {"action": "return"}
    assert _parse("release", config) == {"action": "release"}
    assert _parse("wave", config) == {"action": "sequence", "name": "wave"}
    assert _parse("go to torch", config) == {
        "action": "go_place", "name": "torch"}
    assert _parse("shoulder thirty", config) == {
        "action": "move", "joint": "shoulder", "angle": 30}


# -- bench assistant refuses uncalibrated work ------------------------------------


def test_bench_fetch_refuses_uncalibrated(armed_robot, tmp_path):
    from bench import BenchAssistant
    from places import PlaceBook

    places = PlaceBook(path=str(tmp_path / "places.json"))
    bench = BenchAssistant(armed_robot, places)
    assert bench.fetch("screwdriver") is False
    assert bench.current_object is None


# -- buzzer volume / mute (pulse-density engine, ported from ARC_Grok) ---------


def test_buzzer_volume_and_mute(config):
    # Regression (2026-12-13): volume used to be stored but never applied
    # (TonalBuzzer is always full square wave = max volume).
    buzzer = ArcBuzzer(config, sim=True)
    assert buzzer.volume == config["buzzer"]["volume"]  # config applied
    assert buzzer._density() == pytest.approx(buzzer.volume ** 2)
    assert buzzer.set_volume(0.5) == 0.5
    assert buzzer._density() == pytest.approx(0.25)
    assert buzzer.set_volume(2.0) == 1.0  # clamped
    assert buzzer.volume_word("quiet") == 0.1
    assert buzzer.volume_word("off") == 0.0
    assert buzzer.volume_word("normal") == buzzer.default_volume
    assert buzzer.nudge_volume(0.1) == pytest.approx(
        buzzer.default_volume + 0.1)
    # Mute is separate from volume and survives a volume report.
    buzzer.set_muted(True)
    assert buzzer.muted is True
    buzzer.play("ack")  # silent no-op in sim, must not raise or hang
    buzzer.set_muted(False)
    assert buzzer.muted is False


def test_voice_volume_and_sound_commands(config):
    assert _parse("volume quiet", config) == {
        "action": "volume", "level": "quiet"}
    assert _parse("quieter", config) == {"action": "volume", "delta": -0.1}
    assert _parse("louder", config) == {"action": "volume", "delta": 0.1}
    assert _parse("sound off", config) == {"action": "sound", "on": False}
    assert _parse("sound on", config) == {"action": "sound", "on": True}
    assert _parse("mute", config) == {"action": "sound", "on": False}


# -- Work-mode sound grammar / personality prototype ---------------------------


def test_feedback_tunes_exist_in_config_and_defaults(config):
    buzzer = ArcBuzzer(config, sim=True)
    for event, tune in EVENT_TUNES.items():
        assert tune in config["buzzer"]["tunes"], event
        assert tune in buzzer.tunes, event
    assert config["personality"]["default_mode"] == "work"


def test_feedback_off_suppresses_routine_but_not_safety(config):
    buzzer = ArcBuzzer(config, sim=True)
    feedback = Feedback(buzzer, config)
    assert feedback.mode == "work"
    assert feedback.event("understood") is True
    feedback.set_mode("off")
    assert feedback.event("done") is False
    assert feedback.event("fault") is True
    assert feedback.event("holding_reminder") is True
    assert buzzer.played == ["understood", "fault", "holding_reminder"]


def test_feedback_focus_suppresses_routine_until_relax(config):
    buzzer = ArcBuzzer(config, sim=True)
    feedback = Feedback(buzzer, config)
    feedback.set_focus(True)
    assert feedback.effective_mode == "off"
    assert feedback.event("heard") is False
    assert feedback.event("stopped") is True
    feedback.set_focus(False)
    assert feedback.event("heard") is True
    assert buzzer.played == ["stopped", "heard"]


def test_personality_voice_and_cli_commands(config, robot, tmp_path):
    assert _parse("personality work", config) == {
        "action": "personality", "mode": "work"}
    assert _parse("personality off", config) == {
        "action": "personality", "mode": "off"}
    assert _parse("focus", config) == {"action": "focus", "on": True}
    assert _parse("relax", config) == {"action": "focus", "on": False}

    from bench import BenchAssistant
    from behaviors import NudgeMemory
    from places import PlaceBook

    places = PlaceBook(path=str(tmp_path / "places.json"))
    ctx = Context(
        robot,
        Kinematics(config),
        places,
        BenchAssistant(robot, places),
        NudgeMemory(),
        ArcBuzzer(config, sim=True),
    )
    assert parse_cli("personality lively", ctx) == {
        "action": "personality", "mode": "lively"}
    assert parse_cli("personality", ctx) == {"action": "personality"}
    assert parse_cli("motion", ctx) == {"action": "motion"}
    assert parse_cli("motion full", ctx) == {
        "action": "motion", "profile": "full"}
    assert parse_cli("motion smooth", ctx) == {
        "action": "motion", "profile": "smooth"}
    assert parse_cli("motion speed 180", ctx) == {
        "action": "motion", "limit": "max_velocity", "value": 180.0}
    assert parse_cli("motion accel 1200", ctx) == {
        "action": "motion", "limit": "max_acceleration", "value": 1200.0}
    assert parse_cli("help", ctx) == {"action": "help"}
    assert parse_cli("focus", ctx) == {"action": "focus", "on": True}
    assert parse_cli("relax", ctx) == {"action": "focus", "on": False}


def test_execute_emits_semantic_feedback(config, robot, tmp_path):
    from bench import BenchAssistant
    from behaviors import NudgeMemory
    from places import PlaceBook

    places = PlaceBook(path=str(tmp_path / "places.json"))
    buzzer = ArcBuzzer(config, sim=True)
    ctx = Context(
        robot,
        Kinematics(config),
        places,
        BenchAssistant(robot, places),
        NudgeMemory(),
        buzzer,
    )

    # Fetch is understood first, then refused while uncalibrated.
    execute(ctx, {"action": "fetch", "object": "screwdriver"})
    assert buzzer.played == ["understood", "refused"]

    # Wake has its own state-transition earcon.
    buzzer.played.clear()
    execute(ctx, {"action": "wake"})
    assert buzzer.played == ["wake"]

    # Short successful commands acknowledge completion only.
    buzzer.played.clear()
    execute(ctx, {"action": "move", "joint": "shoulder", "angle": -30})
    assert buzzer.played == ["done"]

    # Personality Off suppresses routine done, but not stopped/fault.
    execute(ctx, {"action": "personality", "mode": "off"})
    buzzer.played.clear()
    execute(ctx, {"action": "move", "joint": "shoulder", "angle": -25})
    execute(ctx, {"action": "stop"})
    assert buzzer.played == ["stopped"]



def test_pour_requires_bottle_and_restores_roll(
        config, armed_robot, tmp_path):
    from bench import BenchAssistant
    from behaviors import NudgeMemory
    from places import PlaceBook

    places = PlaceBook(path=str(tmp_path / "places.json"))
    ctx = Context(
        armed_robot,
        Kinematics(config),
        places,
        BenchAssistant(armed_robot, places),
        NudgeMemory(),
        ArcBuzzer(config, sim=True),
    )
    execute(ctx, {"action": "pour"})
    assert armed_robot.get_current_angles()["wrist_roll"] == 0

    assert parse_cli("pour drink", ctx) == {"action": "pour"}
    armed_robot.move_all({"base": -75, "shoulder": 65, "elbow": 40,
                          "wrist_pitch": 27})
    armed_robot.grasp("shochu_bottle")
    buzzer = ctx.sound
    buzzer.played.clear()
    execute(ctx, {"action": "pour"})
    angles = armed_robot.get_current_angles()
    assert angles["base"] == 0
    assert angles["shoulder"] == -30
    assert angles["elbow"] == -30
    assert angles["wrist_pitch"] == 0
    assert angles["wrist_roll"] == 0
    assert angles["gripper"] == -40
    assert "question" in buzzer.played
    assert armed_robot.holding_object == "shochu_bottle"

    # An eased grip is still a hold: pour re-grips before moving home.
    armed_robot.safety._grip_since -= 61
    assert armed_robot.check_safety() == "ease_off"
    assert armed_robot.holding_object == "shochu_bottle"
    assert armed_robot.get_current_angles()["gripper"] == -45
    execute(ctx, {"action": "pour"})
    assert armed_robot.get_current_angles()["gripper"] == -40
    assert not armed_robot.grip_eased


def test_background_voice_coexists_and_stop_bypasses_queue(
        config, armed_robot, tmp_path):
    import threading
    import time

    from bench import BenchAssistant
    from behaviors import NudgeMemory
    from places import PlaceBook

    class FakeVoice:
        bit_mm = 5
        place_words = config["voice"]["place_words"]
        procedures = list(config["procedures"])
        objects = list(config["objects"])

        def __init__(self):
            self.phrases = iter(["up twenty", "stop", "voice off"])
            self.closed = False

        def listen_result(self, stop_event=None):
            if stop_event is not None and stop_event.is_set():
                return {"text": None}
            try:
                return {"text": next(self.phrases)}
            except StopIteration:
                time.sleep(0.01)
                return {"text": None}

        def close(self):
            self.closed = True

    places = PlaceBook(path=str(tmp_path / "places.json"))
    ctx = Context(
        armed_robot,
        Kinematics(config),
        places,
        BenchAssistant(armed_robot, places),
        NudgeMemory(),
        ArcBuzzer(config, sim=True),
    )
    fake = FakeVoice()
    done = threading.Event()
    service = VoiceService(
        ctx, controller_factory=lambda: fake,
        on_command_done=done.set)
    assert service.start()
    assert done.wait(timeout=2.0)
    deadline = time.time() + 2.0
    while service.running and time.time() < deadline:
        time.sleep(0.01)
    assert not service.running
    assert fake.closed
    assert armed_robot.stop_requested


def test_rock_on_restores_pose_and_refuses_while_holding(
        config, armed_robot, tmp_path):
    from bench import BenchAssistant
    from behaviors import NudgeMemory
    from places import PlaceBook

    places = PlaceBook(path=str(tmp_path / "places.json"))
    buzzer = ArcBuzzer(config, sim=True)
    ctx = Context(
        armed_robot,
        Kinematics(config),
        places,
        BenchAssistant(armed_robot, places),
        NudgeMemory(),
        buzzer,
    )
    assert parse_cli("rock on", ctx) == {"action": "rock_on"}
    before = armed_robot.get_current_angles()
    execute(ctx, {"action": "rock_on"})
    assert "back_in_black_riff" in buzzer.played
    assert armed_robot.get_current_angles() == before

    assert parse_cli("jingle bells", ctx) == {"action": "jingle_bells"}
    execute(ctx, {"action": "jingle_bells"})
    assert "jingle_bells" in buzzer.played
    assert armed_robot.get_current_angles() == before

    armed_robot.grasp("shochu_bottle")
    buzzer.played.clear()
    execute(ctx, {"action": "rock_on"})
    assert "back_in_black_riff" not in buzzer.played
    execute(ctx, {"action": "jingle_bells"})
    assert "jingle_bells" not in buzzer.played


def test_lively_feedback_uses_r2_tunes(config):
    buzzer = ArcBuzzer(config, sim=True)
    feedback = Feedback(buzzer, config)
    feedback.set_mode("lively")
    for event, tune in LIVELY_EVENT_TUNES.items():
        assert tune in config["buzzer"]["tunes"], event
        assert tune in buzzer.tunes, event
        assert feedback.event(event) is True
    assert buzzer.played == list(LIVELY_EVENT_TUNES.values())


def test_actual_commands_acknowledge_in_lively_and_voice(config, robot,
                                                         tmp_path):
    from bench import BenchAssistant
    from behaviors import NudgeMemory
    from places import PlaceBook

    places = PlaceBook(path=str(tmp_path / "places.json"))
    buzzer = ArcBuzzer(config, sim=True)
    ctx = Context(
        robot,
        Kinematics(config),
        places,
        BenchAssistant(robot, places),
        NudgeMemory(),
        buzzer,
    )
    execute(ctx, {"action": "wake"})
    buzzer.played.clear()

    # Work keyboard joint move: completion only.
    execute(ctx, {"action": "move", "joint": "elbow", "angle": -30})
    assert buzzer.played == ["done"]

    # Work voice joint move: understood before motion, done after.
    buzzer.played.clear()
    execute(
        ctx,
        {"action": "move", "joint": "elbow", "angle": -25},
        source="voice",
    )
    assert buzzer.played == ["understood", "done"]

    # Lively keyboard joint move: R2 understood before, R2 done after.
    execute(ctx, {"action": "personality", "mode": "lively"})
    buzzer.played.clear()
    execute(ctx, {"action": "move", "joint": "elbow", "angle": -30})
    assert buzzer.played == ["r2_understood", "r2_done"]



# -- Lively idle personality ---------------------------------------------------


def _idle_setup(config, robot, clock):
    buzzer = ArcBuzzer(config, sim=True)
    feedback = Feedback(buzzer, config)
    feedback.set_mode("lively")
    idle = IdlePersonality(
        robot, feedback, config, clock=clock,
        rng=random.Random(7), sleeper=lambda seconds: None)
    return buzzer, feedback, idle


def test_lively_idle_escalates_and_restores_home(config, armed_robot, clock):
    buzzer, feedback, idle = _idle_setup(config, armed_robot, clock)
    home = armed_robot.get_current_angles()

    clock.advance(179)
    assert idle.tick() is None
    clock.advance(1)
    assert idle.tick() == 1
    assert armed_robot.get_current_angles() == home
    assert buzzer.played == ["r2_curious"]

    clock.advance(420)
    assert idle.tick() == 2
    assert armed_robot.get_current_angles() == home

    clock.advance(600)
    assert idle.tick() == 3
    assert armed_robot.get_current_angles() == home
    assert buzzer.played[-1] == "r2_unsure"  # bored question

    # No repeat until the polite bored-repeat interval.
    clock.advance(1199)
    assert idle.tick() is None
    clock.advance(1)
    assert idle.tick() == 3

    # Any activity resets boredom.
    idle.note_activity()
    assert idle.stage == 0
    assert idle.tick() is None


def test_lively_idle_guardrails(config, armed_robot, clock):
    buzzer, feedback, idle = _idle_setup(config, armed_robot, clock)
    clock.advance(3600)

    feedback.set_mode("work")
    assert idle.tick() is None
    feedback.set_mode("lively")
    feedback.set_focus(True)
    assert idle.tick() is None
    feedback.set_focus(False)

    armed_robot.holding_object = "pen"
    assert idle.tick() is None
    armed_robot.holding_object = None

    armed_robot.move_joint("elbow", -10)  # no longer parked near HOME
    assert idle.tick() is None
    armed_robot.home()
    assert idle.tick() == 3
    assert buzzer.played == ["r2_unsure"]


def test_lively_idle_never_wakes_disarmed_robot(config, robot, clock):
    buzzer, feedback, idle = _idle_setup(config, robot, clock)
    clock.advance(7200)
    assert robot.armed is False
    assert idle.tick() is None
    assert robot.armed is False
    assert buzzer.played == []


def test_idle_cli_commands(config, robot, tmp_path):
    from bench import BenchAssistant
    from behaviors import NudgeMemory
    from places import PlaceBook

    places = PlaceBook(path=str(tmp_path / "places.json"))
    ctx = Context(
        robot,
        Kinematics(config),
        places,
        BenchAssistant(robot, places),
        NudgeMemory(),
        ArcBuzzer(config, sim=True),
    )
    assert parse_cli("idle", ctx) == {"action": "idle"}
    assert parse_cli("idle test", ctx) == {"action": "idle", "stage": 1}
    assert parse_cli("idle curious", ctx) == {"action": "idle", "stage": 2}
    assert parse_cli("idle bored", ctx) == {"action": "idle", "stage": 3}


def test_safety_monitor_eases_grip_without_another_command(
        config, armed_robot, tmp_path):
    from bench import BenchAssistant
    from behaviors import NudgeMemory
    from places import PlaceBook

    places = PlaceBook(path=str(tmp_path / "places.json"))
    ctx = Context(
        armed_robot,
        Kinematics(config),
        places,
        BenchAssistant(armed_robot, places),
        NudgeMemory(),
        ArcBuzzer(config, sim=True),
    )
    armed_robot.open_gripper()
    armed_robot.grasp("pen")
    armed_robot.safety._grip_since -= 61
    monitor = SafetyMonitor(ctx, interval_s=0.01)
    assert monitor.check_once() == "ease_off"
    assert armed_robot.holding_object == "pen"
    assert armed_robot.grip_eased


def test_voice_spoken_object_names_and_camera_phrases(config):
    objects = list(config["objects"])
    procedures = list(config["procedures"])
    grammar = build_grammar(
        config["voice"]["place_words"], procedures, objects)
    # "shochu" and "unmute" are not in the small Vosk lexicon; keeping
    # them in the grammar only spams vocabulary warnings.
    assert "fetch bottle" in grammar
    assert not any("shochu" in phrase for phrase in grammar)
    assert "unmute" not in grammar
    assert "sound on" in grammar
    assert "volume quiet" in grammar
    assert parse_command(
        "fetch shochu bottle", objects=objects,
        procedures=procedures) == {
            "action": "fetch", "object": "shochu_bottle"}
    assert parse_command(
        "take a photo", objects=objects,
        procedures=procedures) == {"action": "photo"}
    assert parse_command(
        "take", objects=objects,
        procedures=procedures) == {"action": "procedure", "name": "take"}
    assert parse_command("motion full") == {
        "action": "motion", "profile": "full"}
    assert parse_command("motion smooth") == {
        "action": "motion", "profile": "smooth"}
    # Bare directions are one standard nudge, as Caleb expected.
    assert parse_command("up") == {
        "action": "nudge", "dx": 0, "dy": 0, "dz": 5}
    assert parse_command("forward") == {
        "action": "nudge", "dx": 5, "dy": 0, "dz": 0}
    # Compound angles and natural synonyms.
    assert parse_command("base forty five") == {
        "action": "move", "joint": "base", "angle": 45}
    assert parse_command("elbow minus fifteen") == {
        "action": "move", "joint": "elbow", "angle": -15}
    assert parse_command(
        "please bring me the bottle", objects=objects) == {
            "action": "fetch", "object": "shochu_bottle"}
    assert parse_command("wake up please") == {"action": "wake"}
    assert parse_command("full power") == {
        "action": "motion", "profile": "full"}
    assert parse_command("look at me") == {
        "action": "sequence", "name": "point"}
    # Unitless voice nudges are millimetres, matching typed nudges.
    assert "up ten" in grammar
    assert parse_command("up ten") == {
        "action": "nudge", "dx": 0, "dy": 0, "dz": 10}
    assert parse_command("down fifty") == {
        "action": "nudge", "dx": 0, "dy": 0, "dz": -50}
    assert parse_command("forward thirty") == {
        "action": "nudge", "dx": 30, "dy": 0, "dz": 0}
    # State commands are exact: containing "wake" is not a wake.
    assert parse_command("forward wake") is None
    assert parse_command("bring") == {"action": "fetch_unspecified"}
    assert parse_command("grip") == {"action": "grasp_unspecified"}
    assert parse_command("pour me a drink") == {"action": "pour"}
    assert parse_command("pour drink") == {"action": "pour"}
    assert parse_command("pour me") == {"action": "pour"}
    assert parse_command("gripper") == {"action": "grasp_unspecified"}
    assert parse_command(
        "grip bottle", objects=objects) == {
            "action": "grasp", "object": "shochu_bottle"}
    assert parse_command("voice off") == {"action": "voice_off"}
    assert parse_command("rock on") == {"action": "rock_on"}
    assert parse_command("jingle bells") == {"action": "jingle_bells"}
    # Every phrase Vosk can return must parse to a command.
    for phrase in grammar:
        assert parse_command(
            phrase,
            place_words=config["voice"]["place_words"],
            procedures=procedures,
            objects=objects) is not None, phrase


def test_voice_result_confidence_average():
    result = {"result": [{"conf": 0.8}, {"conf": 0.6}, {"word": "x"}]}
    assert _result_confidence(result) == pytest.approx(0.7)
    assert _result_confidence({}) is None


def _make_fake_vosk_model(path):
    (path / "am").mkdir(parents=True)
    (path / "conf").mkdir()
    (path / "graph").mkdir()
    (path / "am" / "final.mdl").write_bytes(b"model")
    (path / "conf" / "mfcc.conf").write_text("mfcc")
    return path


def test_voice_model_resolution_rejects_empty_folder(tmp_path):
    empty = tmp_path / "vosk-model-small-en-us-0.15"
    empty.mkdir()
    resolved, searched = resolve_model_path(str(empty))
    assert resolved is None
    assert searched == [empty]
    _make_fake_vosk_model(empty)
    resolved, _ = resolve_model_path(str(empty))
    assert resolved == empty
    assert _is_valid_model(empty)


def test_voice_setup_downloads_and_extracts_model(tmp_path, monkeypatch):
    import io
    import zipfile
    import voice_control

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("vosk-model-small-en-us-0.15/am/final.mdl", b"m")
        bundle.writestr("vosk-model-small-en-us-0.15/conf/mfcc.conf", "c")
        bundle.writestr("vosk-model-small-en-us-0.15/graph/HCLr.fst", b"g")
    payload = buffer.getvalue()

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(
        voice_control.urllib.request, "urlopen",
        lambda url, timeout=60: Response(payload))
    destination = tmp_path / "vosk-model-small-en-us-0.15"
    result = setup_voice_model(
        {"voice": {"model_path": str(destination)}})
    assert result == destination
    assert _is_valid_model(destination)


def test_camera_capture_uses_ffmpeg_when_available(tmp_path, monkeypatch):
    import camera

    def fake_run(command, **kwargs):
        path = command[-1]
        with open(path, "wb") as f:
            f.write(b"jpeg")
        return type("Result", (), {
            "returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(camera.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(camera.subprocess, "run", fake_run)
    path = camera.capture_photo(
        {"camera": {"output_dir": str(tmp_path)}})
    assert path.exists()
    assert path.read_bytes() == b"jpeg"


def test_place_book_save_is_atomic(tmp_path):
    from places import PlaceBook

    path = tmp_path / "places.json"
    places = PlaceBook(path=str(path))
    assert places.remember("torch", {"base": 10, "shoulder": -30})
    assert path.exists()
    assert not (tmp_path / "places.json.tmp").exists()
    assert PlaceBook(path=str(path)).get("torch")["joints"]["base"] == 10


def test_python_sources_are_ascii_only():
    """Witcher's terminal is latin-1; extended characters crash prints."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            path.read_text(encoding="ascii")
        except UnicodeDecodeError:
            offenders.append(str(path.relative_to(root)))
    assert offenders == []
