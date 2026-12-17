"""
Bench assistant layer (Phase 1) - ARC's first useful job.

fetch / return / hold / release for known objects in fixed tray
slots, delivered to one fixed handover point. See
ARC-Bench-Assistant-Phase1.md in the project files.

IMPORTANT - nothing here invents a pose. Slot approach/grasp poses and
the handover pose are TAUGHT places (use: remember slot_a_approach
etc. once the tray is marked out). Until a slot's places exist and its
"calibrated" flag in config.json is set true, fetch/return refuse
with a TO CALIBRATE message instead of guessing where the tray is.
That refusal is deliberate: an invented pose with a screwdriver in the
gripper is worse than no pose at all.
"""

from robot import MotionStoppedError


class BenchAssistant:
    def __init__(self, robot, places, config=None):
        self.robot = robot
        self.places = places
        cfg = config if config is not None else robot.config
        self.bench_cfg = cfg.get("bench", {})
        self.objects = cfg.get("objects", {})
        self.current_object = None   # what we believe we're carrying
        self.current_slot = None

    # -- helpers ---------------------------------------------------------

    def slot_for_object(self, object_name):
        slot_name = (self.objects.get(object_name) or {}).get("slot")
        if slot_name:
            return slot_name
        for name, slot in (self.bench_cfg.get("slots") or {}).items():
            if slot.get("object") == object_name:
                return name
        return None

    def _slot(self, slot_name):
        return (self.bench_cfg.get("slots") or {}).get(slot_name)

    def _place_joints(self, place_name):
        entry = self.places.get(place_name) if self.places else None
        if not entry:
            return None
        return entry.get("joints") or None

    def _check_slot_ready(self, slot_name, slot):
        """Return a problem string, or None if fetch/return may run."""
        if slot is None:
            return f"unknown tray slot '{slot_name}'"
        if not slot.get("calibrated"):
            return (
                f"TO CALIBRATE: slot '{slot_name}' is not calibrated. "
                f"Teach '{slot.get('approach_place')}' and "
                f"'{slot.get('grasp_place')}' with remember, dry-run "
                f"them, then set calibrated=true for {slot_name} in "
                f"config.json."
            )
        for key in ("approach_place", "grasp_place"):
            if self._place_joints(slot.get(key)) is None:
                return (
                    f"TO CALIBRATE: place '{slot.get(key)}' for slot "
                    f"'{slot_name}' has not been taught yet "
                    f"(remember {slot.get(key)})."
                )
        return None

    def _handover_joints(self):
        handover = self.bench_cfg.get("handover") or {}
        if not handover.get("calibrated"):
            return None, (
                "TO CALIBRATE: the handover point is not calibrated. "
                f"Teach '{handover.get('place', 'handover')}' with "
                f"remember, then set bench.handover.calibrated=true "
                f"in config.json."
            )
        joints = self._place_joints(handover.get("place", "handover"))
        if joints is None:
            return None, (
                f"TO CALIBRATE: handover place "
                f"'{handover.get('place')}' has not been taught yet."
            )
        return joints, None

    def _go(self, joints):
        self.robot.move_all(joints, profile="smooth")

    def _sync_carried_state(self):
        """Keep bench state honest if motion stops mid-operation."""
        held = getattr(self.robot, "holding_object", None)
        if held is not None:
            self.current_object = held
            self.current_slot = self.current_slot or self.slot_for_object(held)
        elif self.current_object is not None:
            # The gripper opened (or eased off) before the stop.
            self.current_object = None
            self.current_slot = None

    # -- operations --------------------------------------------------------

    def fetch(self, object_name):
        """Pick `object_name` from its tray slot and deliver to handover."""
        if object_name not in self.objects:
            print(f"Unknown object '{object_name}'. Known: "
                  f"{', '.join(sorted(self.objects))}")
            return False
        slot_name = self.slot_for_object(object_name)
        slot = self._slot(slot_name)
        problem = self._check_slot_ready(slot_name, slot)
        if problem:
            print(f"Cannot fetch '{object_name}': {problem}")
            return False
        handover, problem = self._handover_joints()
        if problem:
            print(f"Cannot fetch '{object_name}': {problem}")
            return False

        print(f"Fetching '{object_name}' from {slot_name}...")
        try:
            self._go(self._place_joints(slot["approach_place"]))
            self._go(self._place_joints(slot["grasp_place"]))
            self.robot.grasp(object_name)
            # Returning to the approach pose IS the lift: it is taught
            # above the slot, so going back there raises the object clear.
            self._go(self._place_joints(slot["approach_place"]))
            self._go(handover)
        except MotionStoppedError:
            self._sync_carried_state()
            raise
        self.current_object = object_name
        self.current_slot = slot_name
        print(f"'{object_name}' is at the handover point. "
              f"'release' to hand it over, 'return' to put it back.")
        return True

    def return_item(self):
        """Return the currently carried object to its tray slot."""
        if self.current_object is None:
            print("Not carrying anything - nothing to return.")
            return False
        slot_name = self.current_slot or self.slot_for_object(
            self.current_object)
        slot = self._slot(slot_name)
        problem = self._check_slot_ready(slot_name, slot)
        if problem:
            print(f"Cannot return: {problem}")
            return False

        print(f"Returning '{self.current_object}' to {slot_name}...")
        try:
            self._go(self._place_joints(slot["approach_place"]))
            self._go(self._place_joints(slot["grasp_place"]))
            self.robot.open_gripper()
            self._go(self._place_joints(slot["approach_place"]))
            self.robot.home()
        except MotionStoppedError:
            self._sync_carried_state()
            raise
        print("Returned.")
        self.current_object = None
        self.current_slot = None
        return True

    def hold(self):
        """Hold the carried object steady at the handover point.
        Subject to the gripper hold timeout in safety.py - at 60 s of
        continuous grip the supervisor eases the gripper off, even in
        a commanded hold. That is intentional (Phase 1 plan)."""
        if self.current_object is None:
            print("Not carrying anything - nothing to hold.")
            return False
        handover, problem = self._handover_joints()
        if problem:
            print(f"Cannot hold: {problem}")
            return False
        try:
            self._go(handover)
        except MotionStoppedError:
            self._sync_carried_state()
            raise
        print(f"Holding '{self.current_object}' at the handover point. "
              f"Grip timeout still applies "
              f"({self.robot.safety.release_s:.0f}s max).")
        return True

    def release(self):
        """Hand over whatever is carried: open the gripper here."""
        try:
            self.robot.release()
        except MotionStoppedError:
            self._sync_carried_state()
            raise
        self.current_object = None
        self.current_slot = None
        return True
