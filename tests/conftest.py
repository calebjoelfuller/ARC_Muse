import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot import Robot  # noqa: E402


def load_config():
    with open(ROOT / "config.json", encoding="utf-8") as f:
        return json.load(f)


class FakeClock:
    """Manually advanced clock for the safety supervisor."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture()
def config():
    return load_config()


@pytest.fixture()
def clock():
    return FakeClock()


@pytest.fixture()
def robot(config, clock):
    # Deep copy: some tests tweak thresholds and must not leak changes.
    return Robot(config=copy.deepcopy(config), sim=True, clock=clock)


@pytest.fixture()
def armed_robot(robot):
    robot.arm()
    return robot
