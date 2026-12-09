"""Specs written for schema_version 1, before genesis-forge 1.3 deprecated the EntityManager."""

import copy

from genesis_forge.spec import SCHEMA_VERSION, Spec, upgrade, validate

ROBOT = {"$ref": "robot"}


def v1(*managers: dict, imports: list[str] | None = None) -> dict:
    return {
        "schema_version": 1,
        "name": "old",
        "imports": imports or [],
        "scene": {"robot": {"file": "go2.urdf"}},
        "managers": list(managers),
    }


def entity_manager(manager_id="robot_manager", entity=ROBOT, **on_reset) -> dict:
    return {
        "id": manager_id,
        "class": "EntityManager",
        "args": {"entity": entity, "on_reset": on_reset},
    }


def fn(name: str, **args) -> dict:
    return {"$fn": name, "args": args}


def rewards(**cfg) -> dict:
    return {"id": "rewards", "class": "RewardManager", "args": {"cfg": cfg}}


def test_resets_move_to_an_event_manager_in_its_place(registry):
    old = v1(
        {
            "id": "actuators",
            "class": "ActuatorManager",
            "args": {"joint_names": [".*"]},
        },
        entity_manager(position={"fn": fn("reset.position", position=[0, 0, 0.4])}),
        rewards(
            up={
                "weight": 1,
                "fn": fn(
                    "rewards.lin_vel_z_l2", entity_manager={"$ref": "robot_manager"}
                ),
            }
        ),
    )
    new = upgrade(old)

    assert new["schema_version"] == SCHEMA_VERSION == 2
    assert [m["class"] for m in new["managers"]] == [
        "ActuatorManager",
        "EventManager",
        "RewardManager",
    ]
    events = new["managers"][1]
    assert events["id"] == "events"
    # The robot is every function's default entity, so it isn't written out
    assert events["args"] == {
        "on_reset": {"position": {"fn": fn("reset.position", position=[0, 0, 0.4])}}
    }
    assert new["managers"][2]["args"]["cfg"]["up"]["fn"] == fn("rewards.lin_vel_z_l2")
    assert validate(Spec.from_dict(new), registry) == []
    # The spec it was given is left as it was
    assert old["managers"][1]["class"] == "EntityManager"


def test_an_entity_other_than_the_robot_is_passed_to_each_function():
    box = {"$ref": "box"}
    new = upgrade(
        v1(
            entity_manager(
                "box_manager", box, place={"fn": fn("reset.randomize_annulus_position")}
            ),
            rewards(
                clear={
                    "weight": -1,
                    "fn": fn(
                        "rewards.keep_clear", entity_manager={"$ref": "box_manager"}
                    ),
                }
            ),
        )
    )
    events, reward = new["managers"]
    assert events["args"]["on_reset"]["place"]["fn"]["args"] == {"entity": box}
    assert reward["args"]["cfg"]["clear"]["fn"]["args"] == {"entity": box}


def test_resets_join_an_event_manager_already_there():
    shove = {
        "fn": fn("events.push_force", entity_manager={"$ref": "robot_manager"}),
        "interval_range_s": [4, 8],
        "duration_range_s": 0.2,
    }
    new = upgrade(
        v1(
            entity_manager(position={"fn": fn("reset.position")}),
            entity_manager(
                "ball_manager", {"$ref": "ball"}, position={"fn": fn("reset.position")}
            ),
            {
                "id": "pushes",
                "class": "EventManager",
                "args": {"cfg": {"shove": shove}},
            },
        )
    )
    (events,) = new["managers"]
    assert events["id"] == "pushes"
    # cfg is on_interval now, and the push reads the robot by default
    assert events["args"]["on_interval"]["shove"]["fn"] == fn("events.push_force")
    assert "cfg" not in events["args"]
    # Two items of the same name keep both, the second named for its manager
    assert events["args"]["on_reset"] == {
        "position": {"fn": fn("reset.position")},
        "ball_manager_position": {"fn": fn("reset.position", entity={"$ref": "ball"})},
    }


def test_an_entity_manager_your_own_code_refers_to_is_kept():
    custom = fn("my_rewards.upright", entity_manager={"$ref": "robot_manager"})
    new = upgrade(
        v1(
            entity_manager(position={"fn": fn("reset.position")}),
            rewards(upright={"weight": 1, "fn": custom}),
            imports=["my_rewards"],
        )
    )
    assert [m["class"] for m in new["managers"]] == [
        "EventManager",
        "EntityManager",
        "RewardManager",
    ]
    # Its resets moved, but your function still reads the entity through it
    assert "on_reset" not in new["managers"][1]["args"]
    assert new["managers"][2]["args"]["cfg"]["upright"]["fn"] == custom


def test_a_reset_written_as_code_stays_with_its_entity_manager():
    # A plain function was called with the entity, which an event isn't
    manager = entity_manager(position={"fn": {"$code": "my_resets:place"}})
    new = upgrade(v1(copy.deepcopy(manager)))
    assert new["managers"] == [manager]


def test_renamed_functions_and_settings():
    velocity = {
        "id": "velocity",
        "class": "VelocityCommandManager",
        "args": {
            "range": {},
            "standing_probability": 0.1,
            "debug_visualizer_cfg": {
                "standing_color": [1, 0, 0, 1],
                "envs_idx": [0],
                "fps": 10,
            },
        },
    }
    observations = {
        "id": "observations",
        "class": "ObservationManager",
        "args": {"cfg": {"power": {"fn": fn("observations.dof_power")}}},
    }
    startup = {
        "id": "events",
        "class": "EventManager",
        "args": {
            "on_reset": {
                "mass": {"fn": fn("reset.randomize_link_mass_shift", link_name="base")}
            }
        },
    }
    velocity, observations, startup = upgrade(v1(velocity, observations, startup))[
        "managers"
    ]
    assert velocity["args"] == {
        "range": {},
        "stopped_probability": 0.1,
        "debug_visualizer_cfg": {"stopped_color": [1, 0, 0, 1]},
    }
    assert observations["args"]["cfg"]["power"]["fn"] == fn(
        "observations.entity_dof_power"
    )
    assert startup["args"]["on_reset"]["mass"]["fn"] == fn(
        "randomize.link_mass_shift", link_names="base"
    )


def test_a_current_spec_is_left_alone(basic):
    assert upgrade(basic) is basic


def test_reading_an_old_spec_upgrades_it():
    spec = Spec.from_dict(v1(entity_manager(position={"fn": fn("reset.position")})))
    assert spec.schema_version == SCHEMA_VERSION
    assert [m.cls for m in spec.managers] == ["EventManager"]
