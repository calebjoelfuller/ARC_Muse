# ARC - Hardware TODO

Software hooks for all of these already exist in ARC_Muse; these are
the physical jobs, in priority order. From the gripper burnout
investigation in the project notes.

## 1. Gripper pads - glove fingers over soft backing (do first)
- Cut the fingers off a pair of grippy rubber work gloves and mount
  them on the gripper fingers, with a soft foam/silicone pad behind
  each one (Caleb's design).
- Keep the total pad stack thin - aim ≤3 mm per side. The gripper's
  max opening is only ~5 cm (generic off-the-shelf gripper); thick
  pads eat working width.
- Fix with contact adhesive plus a small cable tie / stitch - gripper
  fingers shear pads sideways.
- Why first: higher friction = less squeeze force needed for the same
  object = less stall current on every grasp. It also stops tool
  handles slipping, which otherwise looks like a software failure.
- The generic gripper itself is flagged for eventual replacement /
  redesign (wider, compliant linkage) - long-term, not Phase 1.

## 2. INA219 current sensing on the gripper servo lead
- Fit an INA219 (or INA226) breakout **inline on the gripper servo's
  power lead only** - not the whole 6V rail, so the other five joints
  don't pollute the signal.
- I2C to the Pi: GPIO 2 (SDA) / 3 (SCL) are **free** in ARC's servo
  map. Default address 0x40.
- Software is ready: `current_sensor.py` (disabled by default). Set
  `safety.current_sensor.enabled: true` in `config.json` once wired.
  Behaviour: a settled reading over `threshold_ma` (default 800 mA -
  calibrate from real grasp logs) backs the gripper off 3°.
- Log current per grasp once fitted; clean / slipping / crushing
  grasps have different signatures, and thresholds should come from
  that data, not guesses.
- Optional later: a second INA219 on the whole 6V rail for battery
  and all-joint stall monitoring.

## 3. FSR pressure pads in the fingertips (only if current sensing is too blunt)
- FSR-402 (or Velostat DIY film) in each fingertip, read via an
  **ADS1115 I2C ADC** - the Pi has no analogue inputs, so the ADC is
  mandatory. I2C bus is already there if item 2 is done.
- Mount each FSR **between** the soft backing pad and the glove
  finger (item 1): foam protects it and spreads the load, glove skin
  gives the friction. Protect from point loads and shear; FSRs drift
  and are threshold sensors (contact / light / firm), not scales.
- FSR measures fingertip force; the INA219 measures motor effort.
  They cover each other's blind spots - FSR catches soft-object
  contact that barely raises current.

## 4. Status LEDs + physical enable button
- The software arm/disarm already exists (`wake` / `sleep`). The
  hardware version: a physical enable button (momentary, to a free
  GPIO) that arms ARC, and status LEDs - at minimum armed (green)
  and grip-warning (amber/red, driven when the safety supervisor
  warns at 45 s).
- Until then: **no motion on boot, ever** is the software equivalent,
  and it stays even after the button exists.
