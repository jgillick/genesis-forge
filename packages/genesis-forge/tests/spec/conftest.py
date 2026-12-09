"""Specs the spec tests share."""

import json
from pathlib import Path

import pytest

from genesis_forge.spec import Registry

BASIC_SPEC = Path(__file__).parents[4] / "examples" / "basic" / "spec.json"


@pytest.fixture(scope="session")
def registry() -> Registry:
    """Everything genesis-forge has for a spec to name, which takes a moment to read."""
    return Registry()


@pytest.fixture
def basic() -> dict:
    return json.loads(BASIC_SPEC.read_text())


@pytest.fixture
def everything(basic) -> dict:
    """The basic spec, with one of each thing a spec can hold that it doesn't already."""
    scene = basic["scene"]
    scene["terrain"] = {
        "type": "layout",
        "grid": [[{"type": "Flat"}, {"type": "RandomUniform"}]],
        "options": {"subterrain_size": [4, 4]},
    }
    scene["sensors"] = {
        "imu": {"type": "IMU", "link": "base", "pos_offset": [0, 0, 0.05]},
        "scan": {
            "type": "Raycaster",
            "link": "base",
            "options": {"pattern": {"type": "GridPattern", "resolution": 0.2}},
        },
    }
    actuators = next(m for m in basic["managers"] if m["id"] == "actuator_manager")
    actuators["args"]["kp"] = {"$obj": "NoisyValue", "args": {"value": 20, "noise": 2}}
    events = next(m for m in basic["managers"] if m["class"] == "EventManager")
    events["args"]["on_startup"] = {
        "foot_friction": {
            "fn": {
                "$fn": "randomize.friction",
                "args": {"link_names": ".*_foot", "ratio_range": [0.7, 1.3]},
            }
        }
    }
    events["args"]["on_interval"] = {
        "shove": {
            "fn": {
                "$fn": "events.push_force",
                "args": {"entity": {"$ref": "robot"}, "force": [10, 40]},
            },
            "interval_range_s": [4, 8],
            "duration_range_s": [0.1, 0.3],
        },
        "hello": {"fn": {"$code": "builtins:print"}},
    }
    basic["managers"] += [
        {
            # Named like the env's own `actions`, so it can't be an attribute by that name
            "id": "actions",
            "class": "ObservationManager",
            "args": {
                "name": "imu",
                "cfg": {
                    "imu": {
                        "fn": {
                            "$fn": "observations.read_imu",
                            "args": {"imu": {"$ref": "sensors.imu"}},
                        }
                    }
                },
            },
        },
    ]
    return basic
