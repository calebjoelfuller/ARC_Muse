# ARC_Muse

Robot control software for **ARC**, Caleb's DUM-E-style 6-DOF robotic
arm, written by Muse (Dec 2026) as the successor to the Grok version
(`ARC_Grok`, the previous best) and the GPT version (`ARC`).

ARC's hardware is finished and proven; this software's job is to make
the arm *useful* - starting with its first real role, **bench
assistant**: fetch / pass / hold light tools and parts from fixed tray
slots to a fixed handover point (see `bench.py` and the Phase 1 plan
in the project notes).

## The arm, as built (Dec 2026)

- **Controller:** Raspberry Pi 3 Model B Rev 1.2, GPIO/Python (pigpio)
- **DOF:** 6 - base, shoulder, elbow, wrist pitch, wrist roll, gripper
- **Servos:** MG996R-style on the five arm joints; **DS3225 on the
  gripper** (fitted 2026-10-30, replacing the original gripper MG996R
  that burnt out on 2026-10-16 holding a pen in a static stall)
- **Base:** Lazy Susan bearing turntable; boards permanently mounted
  on the back of the base; base servo mount reinforced (Nord-Lock
  washers, rubber packing, cable-tie strap)
- **Power:** Nastima **6V, 6Ah, 10A** battery → fuse → switch →
  custom soldered **star-distribution board** with **dual 1000µF
  capacitors**; all six servos run from the board at ~6.7V. A direct
  jumper from Pi GND to battery negative / screw terminal (common
  ground) fixed the severe jitter problem on 2026-10-15 - **do not
  remove it.**

### GPIO map (remapped 2026-09-23 - this is the true map)

| Joint       | GPIO | Wire   |
|-------------|-----:|--------|
| Base        | 23   | yellow |
| Shoulder    | 18   | orange |
| Elbow       | 24   | green  |
| Wrist pitch | 17   | white  |
| Wrist roll  | 27   | grey   |
| Gripper     | 22   | purple |
| Buzzer      | 25   | -      |

Servo signal: 0.5-2.5 ms pulse, native -90..+90°. Per-joint safe
limits are in `config.json` (shoulder -67..65, elbow -90..87,
wrist_pitch -90..28, gripper -58..30).

### The gripper (read this before grasping anything)

The DS3225 gripper: **-58° = fully open, 0° = already loosely
closed.** There is **no "close" command** in ARC_Muse. ARC_Grok's
`close` preset commanded 20° - twenty degrees *past* loose close,
i.e. straight into a stall on any held object. That is the burnout
mechanism. Grasping here is per-object:

```
grasp pen          # closes gently to pen's grasp_angle only
grasp screwdriver  # a different, wider angle for a wider object
```

Grasp angles live in `config.json` under `objects`, are currently
**placeholders marked TO CALIBRATE**, and the code refuses any grasp
angle above 0°. Plus the safety supervisor (below) as a backstop.

## What's different from ARC_Grok / ARC

| | ARC (GPT) | ARC_Grok | ARC_Muse |
|---|---|---|---|
| Status | Stale Aug skeleton | Previous best (v1) | This repo |
| GPIO map | **Wrong** (elbow 13/12) | Correct | Correct |
| Motion on startup | **Auto-homes in constructor** | Homes in main | **None - starts disarmed** |
| Motion profile | Instant, per-joint | Instant (easing only in idle) | **Ramped, synchronised, eased** |
| Out-of-range angle | Raises | **Silently clamps** | **Raises** (validated before moving) |
| Gripper close | n/a | **Hard preset, 20° (stall)** | **Per-object grasp angles, ≤0°** |
| Grip timeout / force | None | None | **Warn 45s, ease-off 60s; optional INA219 current back-off** |
| Bench assistant | No | No | **fetch/return/hold, taught tray slots** |
| Voice | No | Vosk, parser coupled to mic | Parser decoupled + tested; mic loop optional |
| Simulation / tests | No (readme promised tests/) | No | **--sim mock servos; 53 pytest tests** |
| Idle behaviour | No | Yes (fidgets) | Dropped (bench assistant shouldn't wander) |

Kept from Grok, because they worked: kinematics geometry + Jacobian
Cartesian nudges with more/less memory, teachable places, sequences
and procedures, buzzer tunes, the voice grammar idea.
Kept from GPT: the Joint class with safe limits that raise, config
externalised, rest-then-detach on quit.

## Install & run

### On the Pi

```bash
sudo apt install pigpio python3-pigpio   # if not already present
sudo pigpiod                              # hardware PWM daemon
pip install -r requirements.txt           # gpiozero, pigpio, numpy
chmod +x activate                         # once, after pulling
./activate                                # runs python3 main.py
```

### Tests on the Pi

pytest is **not** installed by default, so `python3 -m pytest tests/`
fails with `No module named pytest` until you install it. Use apt —
it installs into the system Python that `python3` actually uses
(plain `pip install pytest` is blocked on newer Raspberry Pi OS by
the externally-managed-environment rule):

```bash
sudo apt install -y python3-pytest
python3 -m pytest tests/ -q    # expect: 53 passed
```

Optional voice mode uses the offline Vosk small English model.
ARC_Muse searches beside `main.py`, in the parent folder, in
`~/ARC Robot/ARC_Grok`, in `~/ARC_Grok`, and in the home folder.
If it is missing or an empty placeholder folder is present, no reboot
is needed: run `voice setup` inside ARC to download and extract it.

```bash
pip install -r requirements-voice.txt    # vosk, pyaudio
# then, inside the CLI:
voice devices   # list microphones
voice setup     # find/download the speech model
voice test      # diagnostic only: level, confidence, transcript, parse
voice           # background voice alongside typed commands
voice off       # stop listening (typed commands keep working)
voice status    # report whether background voice is on
```

`config.json` → `voice.input_device_name` can select a microphone by
name fragment (default `Microsoft`, for Caleb's webcam); set
`voice.input_device` to an index to override it. Voice mode is a
constrained offline grammar, not free-form speech. Grammar phrases use
only words in the small Vosk lexicon — for example "fetch bottle"
rather than "fetch shochu bottle", and "sound on" rather than
"unmute" — so Vosk does not spam vocabulary warnings. Bare directions
("up", "forward") mean one standard nudge; unitless numbers are
millimetres ("up ten", "forward thirty"); joint angles are available
every five degrees; and common synonyms/politeness variants are
recognised. "Pour" / "pour drink" / "pour me a drink" works typed or
spoken, only while ARC is holding the shochu bottle. If the grip had
eased off, ARC re-grips first; then it returns home (preserving the
grip), beeps a question, waits two seconds for a glass to be placed,
smoothly rolls the wrist to the configured pour angle, holds, and
returns upright. There is no wake word yet. Background voice
and typed commands coexist: ordinary voice commands queue serially with
typed work, while spoken "stop" bypasses the queue, cancels queued voice
commands, and requests a cooperative stop of motion already executing.
Spoken "quit" or "voice off" turns listening off without shutting ARC down.

Optional webcam stills use ffmpeg/V4L2 if installed, otherwise OpenCV:

```bash
sudo apt install ffmpeg
# then, inside the CLI:  camera test   (or: photo)
```

Photos are saved under `photos/` by default. Camera vision beyond
stills is future work; it must remain advisory to the normal joint
limits and safety supervisor.

### Simulation mode (any machine, no GPIO)

```bash
pip install numpy pytest
python3 main.py --sim     # mock servos; everything else is real
python3 -m pytest tests/  # the test suite runs in sim mode too
```

On the Pi, use `sudo apt install -y python3-pytest` instead of
`pip install pytest` — see "Tests on the Pi" above.

### First run checklist

1. Software assumes the arm is **physically at REST** (folded, as
   parked) at startup. If it isn't, move it there by hand with power off.
2. ARC starts **disarmed and does not move**. Type `wake` — it arms and
   rises to **HOME (basic alert)**: shoulder angled back, forearm
   straight out. That rise is the sign ARC is on.
3. Try `status`, a small joint move, `home`. Then `sleep` — it folds
   back to REST and disarms. `quit` does the same, then detaches.

## Commands

```
wake / arm            arm + rise to home      sleep / disarm   back to rest, disarm
<joint> <angle>       shoulder -30   (aliases: pitch, roll, grip)
pose <name>           home / rest / stretch (bare name works too)
go <place>            go to a taught place
remember <place>      teach current position as a place
forget <place>        forget a place          places   list places
forward|back|left|right|up|down [mm]          Cartesian nudge
more / less           repeat last nudge / repeat it halved, reversed
open                  open the gripper (the only gripper preset)
grasp <object>        pen / screwdriver / pliers / parts_cup
release               open the gripper here
fetch <object>        bench assistant: tray slot -> handover
return                bench assistant: handover -> tray slot
hold                  bench assistant: hold carried object at handover
sequence <name>       wave / nod / yes / shake / confused / point / drop
procedure <name>      take / give
beep [tune]           ready / heard / understood / done / unsure / ...
personality <mode>    off / work / alive / lively (bare = report)
motion [mode]         full / smooth (bare = report)
motion speed|accel|decel <value>   tune Smooth limits at runtime
stop                  hold position (Ctrl-C once also stops motion)
idle [test|curious|bored]  lively idle report / force a test behaviour
focus / relax         suppress / restore routine personality feedback
sound on|off          buzzer on/off (mute keeps the volume setting)
volume [0..1|up|down|quiet|normal|loud|off]   buzzer volume (bare = report)
status                joint angles + grip xyz from kinematics
parse <text>          test the voice parser on a phrase (no motion)
voice [on|off|status] background voice alongside typed commands
rock on               Back in Black riff + headbang (empty gripper)
jingle bells          Jingle Bells chorus + wrist nods (empty gripper)
voice test            microphone diagnostic, no motion
voice devices         list microphone input devices
voice setup           find/download the Vosk speech model
photo / camera test   capture one webcam still
quit                  rest (if armed), detach, exit
```

## Personality feedback (`feedback.py`, `sounds.py`)

ARC's current voice is a passive piezo buzzer, so Work mode uses a
deterministic earcon grammar rather than speech:

- `ready` / `heard`: listening / speech captured
- `understood`: command accepted
- `done`: task completed
- `unsure`: not understood or clarification needed
- `confirm` / `cancelled`: consequential command awaiting yes/no, or declined
- `refused`: understood, but ARC will not or cannot do it
- `fault`: ARC tried and execution/safety intervention failed the task
- `stopped`: stop received and position held
- `holding_reminder`: grip timeout warning
- `wake` / `sleep`: major state transitions

`personality off|work|alive|lively` selects the mode. Off suppresses
routine feedback but not safety feedback. `focus` temporarily does the
same during teaching or bench work; `relax` restores the selected mode.
Alive currently uses Work feedback and has no autonomous idle
behaviour. Lively uses R2-style prosody: the same event meanings, but
with chirps, pitch bends, warbles, grumbles and yawns (`r2_*` tunes).
Short joint/nudge commands acknowledge acceptance before motion in
Lively mode and in voice mode; Work keyboard commands acknowledge
completion only.

Lively also has guarded idle signs of life (`idle.py`). It never arms
or wakes ARC, and only acts while already armed, empty-handed, parked
near HOME and not in Focus. After 3 minutes inactive it glances
around, after 10 minutes it gets curious, and after 20 minutes it droops,
perks up and asks a bored question. Every behaviour restores the exact
parked pose. Any command resets the boredom clock. Timings live in
`config.json` → `personality.idle`; `idle`, `idle test`,
`idle curious` and `idle bored` report or force-test the stages.
Speech remains a possible future speaker/amplifier upgrade.

## Motion modes (`robot.py`)

ARC has two motion modes:

- **`motion smooth`** (default): synchronised S-curve velocity ramps,
  cruise on longer moves, and a deliberately noticeable deceleration.
  The first S-curve prototype was barely distinguishable from raw on
  the real arm, so Smooth now uses gentler peak velocity and
  acceleration/deceleration limits.
- **`motion full`**: send the target angle straight to each servo and
  let its internal controller supply full effort and natural slowdown.

Wake/sleep/idle, gripper motion, sequences and bench fetch/return
always use Smooth. Full applies to direct joint, pose, place and
Cartesian moves. Bare `motion` reports the current mode and last-move
timing; `motion speed`, `motion accel` and `motion decel` tune Smooth
live so a good-feeling combination can be found on the real arm before
copying it into `config.json`.

## Safety supervisor (`safety.py`)

- **Arm/disarm:** every motion path checks `require_armed()`.
- **Cooperative stop:** `stop`, `freeze`, or Ctrl-C once asks running
  motion, sequences, procedures and bench operations to hold position
  at the next 20 ms tick. Servos are not detached, so ARC does not drop.
  Ctrl-C twice quickly interrupts the program and uses the normal
  rest/detach shutdown path.
- **Grip hold monitor:** while the gripper is continuously closed on
  an object - warn at **45 s**, ease off 5° at **60 s** (configurable
  in `config.json` → `safety`). A background monitor checks every
  second, including while Caleb does nothing; the CLI also checks
  after commands. The 60 s release is a *backup fuse*; the primary
  protection is per-object grasp angles.
- **Current sensing (optional, not fitted):** `current_sensor.py` is
  a code-complete INA219 reader, disabled by default. When fitted on
  the gripper's power lead and enabled in config, an over-threshold
  settled reading backs the gripper off 3°. See `HARDWARE_TODO.md`.

## Calibration TODO (before bench-assistant work)

Nothing in the bench layer invents a pose - it refuses until these
are done:

- [ ] **Grasp angles:** for each object in `config.json`, find its
      real contact angle, set `grasp_angle` = contact + small
      squeeze, set `calibrated: true`. Weigh each object first
      (>250 g = hold-only until proven, per the Phase 1 plan).
- [ ] **Tray slots:** mark the tray, teach `slot_a_approach`,
      `slot_a_grasp`, `slot_b_*`, `slot_c_*` with `remember`, dry-run
      each, then set the slot's `calibrated: true`.
- [ ] **Handover:** teach the `handover` place, set
      `bench.handover.calibrated: true`.
- [ ] **Slot B object:** pliers or tweezers? (Phase 1 open question;
      config currently says pliers.)
- [ ] Then: Slot A only, 20 fetch/return cycles, pass = 18/20 clean.

## Files

```
main.py            CLI + command dispatch
robot.py           Robot: joints, ramped motion, poses, gripper, safety hooks
joint.py           One joint; safe limits raise ValueError
hardware.py        Servo creation; MockServo for simulation
safety.py          Arm/disarm + grip hold timeout supervisor
current_sensor.py  Optional INA219 reader (disabled, hardware not fitted)
kinematics.py      Forward kinematics + Jacobian Cartesian steps (from Grok)
behaviors.py       Sequences, procedures, nudge more/less memory
places.py          Teachable named places (places.json, gitignored)
bench.py           Bench assistant: fetch / return / hold / release
voice_parser.py    Pure text -> command parser (no audio deps, tested)
voice_control.py   Optional Vosk/PyAudio mic loop (lazy imports)
camera.py          Optional webcam still capture (ffmpeg/OpenCV)
feedback.py        Personality modes + semantic feedback events
idle.py            Lively idle signs of life with strict guardrails
sounds.py          Piezo buzzer earcons (Grok pulse-density wave engine)
config.json        All hardware truth: GPIO, limits, geometry, objects, safety
tests/             pytest suite (simulation mode)
```
