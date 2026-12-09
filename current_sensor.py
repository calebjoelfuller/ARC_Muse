"""
Optional INA219 current sensing for the gripper servo.

STATUS: hardware NOT fitted yet (see HARDWARE_TODO.md). This class is
code-complete and disabled by default in config.json
(safety.current_sensor.enabled = false). Until the sensor exists,
read_current_ma() returns None and the rest of the system treats that
as "no information" - it never blocks motion and never raises.

When fitted: wire the INA219 inline on the GRIPPER servo's power lead
only (not the whole rail, so other joints don't pollute the signal).
I2C on the Pi is GPIO 2/3, which are free in ARC's servo map.

The point of the reading: a settled current draw far above the free-
motion baseline means the gripper is pushing into something it cannot
close on - the stall that burnt out the original MG996R on 2026-10-16.
Robot.check_safety() turns an over-threshold reading into a gripper
back-off (see ARC-Gripper-Burnout-Investigation.md, Layer 1).
"""


class INA219Reader:
    def __init__(self, config):
        cfg = (config.get("safety", {}).get("current_sensor") or {})
        self.enabled = bool(cfg.get("enabled", False))
        self.address = int(cfg.get("i2c_address", 0x40))
        self.bus_number = int(cfg.get("i2c_bus", 1))
        self.threshold_ma = float(cfg.get("threshold_ma", 800))
        self._device = None
        self._broken = False

    def _open(self):
        """Open the sensor lazily; any failure disables it quietly."""
        if self._device is not None or self._broken:
            return self._device
        try:
            # Preferred: Adafruit CircuitPython INA219 driver.
            import board
            import busio
            from adafruit_ina219 import INA219

            i2c = busio.I2C(board.SCL, board.SDA)
            self._device = INA219(i2c, addr=self.address)
        except Exception:
            try:
                # Fallback: pi-ina219 style driver.
                from ina219 import INA219 as PiINA219

                self._device = PiINA219(
                    shunt_ohms=0.1, address=self.address,
                    busnum=self.bus_number,
                )
                self._device.configure()
            except Exception as e:
                print(f"INA219 unavailable ({e}); current sensing off.")
                self._broken = True
                self._device = None
        return self._device

    def read_current_ma(self):
        """Current in mA, or None if disabled/unavailable/unreadable."""
        if not self.enabled or self._broken:
            return None
        device = self._open()
        if device is None:
            return None
        try:
            current = getattr(device, "current", None)
            # Adafruit driver exposes .current in mA; pi-ina219 exposes
            # a current() method in mA. Support both shapes.
            if callable(current):
                return float(current())
            if current is not None:
                return float(current)
        except Exception as e:
            print(f"INA219 read failed ({e}); current sensing off.")
            self._broken = True
        return None
