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
        "grid": [[{"type": "Flat"}, {"type": "RandomUniform", "level": 1}]],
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
    scene["objects"] = {
        "obstacles": {
            "shape": "Box",
            "size": [0.1, 0.1, 0.2],
            "count": 3,
            "colors": [[1, 0, 0, 1], [0, 0, 1, 1]],
        },
        "goal": {"shape": "Sphere", "radius": 0.05, "pos": [2, 0, 0.05], "fixed": True},
    }
    # One event for every obstacle, and one for the single goal
    events["args"]["on_reset"]["obstacles"] = {
        "fn": {
            "$fn": "reset.randomize_annulus_position",
            "args": {
                "entity": {"$ref": "objects.obstacles"},
                "radius_range": [0.5, 3.0],
                "z": 0.1,
            },
        }
    }
    events["args"]["on_reset"]["goal"] = {
        "fn": {
            "$fn": "reset.randomize_annulus_position",
            "args": {"entity": {"$ref": "objects.goal"}, "radius_range": [1, 2]},
        }
    }
    rewards = next(m for m in basic["managers"] if m["class"] == "RewardManager")
    rewards["args"]["cfg"]["keep_clear"] = {
        "weight": -1.0,
        "fn": {
            "$fn": "rewards.keep_clear",
            "args": {
                "entities": {"$ref": "objects.goal"},
                "clearance": 0.3,
            },
        },
    }
    # A manager's condition, which the reward manager has to be built after
    rewards["args"]["cfg"]["stand_still"] = {
        "weight": -0.1,
        "fn": {"$fn": "rewards.dof_velocity_l2"},
        "when": {"$ref": "attitude.when_level", "args": {"threshold": 1}},
    }
    basic["managers"] += [
        {
            "id": "attitude",
            "class": "AttitudeCommandManager",
            "args": {"range": [0, 0]},
        },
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
        {
            "id": "terrain_manager",
            "class": "TerrainManager",
            "args": {"layout": {"$ref": "terrain_layout"}},
        },
        curriculum_manager(),
    ]
    # Each environment starts on the subterrain the curriculum has moved it to
    events["args"]["on_reset"]["level"] = {
        "fn": {
            "$fn": "reset.subterrain_center",
            "args": {
                "terrain_manager": {"$ref": "terrain_manager"},
                "subterrain": {"$ref": "curriculum.cfg.terrain.subterrain"},
            },
        }
    }
    return basic


def curriculum_manager() -> dict:
    """A curriculum with an item for each kind of function."""
    first_level_done = {
        "$fn": "curriculum.reward_at_least",
        "args": {"reward": "height_target", "threshold": 0.5},
    }
    return {
        "id": "curriculum",
        "class": "CurriculumManager",
        "args": {
            "cfg": {
                "terrain": {
                    "fn": {
                        "$fn": "curriculum.terrain_level",
                        "args": {
                            "terrain_manager": {"$ref": "terrain_manager"},
                            "promote": first_level_done,
                        },
                    }
                },
                "clear_the_goal": {
                    "when": first_level_done,
                    "cooldown_iterations": 5,
                    "fn": {
                        "$fn": "curriculum.reward_weight",
                        "args": {
                            "reward": "keep_clear",
                            "increment": -1,
                            "limit": -4,
                        },
                    },
                },
                "push_harder": {
                    "fn": {
                        "$fn": "curriculum.fn_param",
                        "args": {
                            "target": {"$ref": "events.on_interval.shove"},
                            "param": "force",
                            "iterations": {"0": [5, 10], "200": [10, 40]},
                        },
                    }
                },
            }
        },
    }
