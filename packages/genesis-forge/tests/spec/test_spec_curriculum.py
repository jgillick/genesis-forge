"""What validation finds in a spec's curriculum."""

import pytest

from genesis_forge.spec import Spec, SpecError, validate
from genesis_forge.spec.refs import Resolver, manager_order, typed_params


def curriculum_items(spec: dict) -> dict:
    return next(
        manager["args"]["cfg"]
        for manager in spec["managers"]
        if manager["class"] == "CurriculumManager"
    )


def item(name: str, when: dict | None = None, **args) -> dict:
    fn = {"$fn": f"curriculum.{name}", "args": args}
    return {"fn": fn, "when": when} if when else {"fn": fn}


SHOVE = {"$ref": "events.on_interval.shove"}
TERRAIN = {"$ref": "terrain_manager"}
GOOD = {
    "$fn": "curriculum.reward_at_least",
    "args": {"reward": "height_target", "threshold": 0.5},
}
WRONG_REWARD = {
    "$fn": "curriculum.reward_at_least",
    "args": {"reward": "gone", "threshold": 0.5},
}


def test_a_curriculum_with_every_function_is_valid(everything, registry):
    assert validate(Spec.from_dict(everything), registry) == []


@pytest.mark.parametrize(
    "added, where, message",
    [
        (item("reward_weight", reward="gone", increment=1), "fn.args.reward", "no reward 'gone'"),
        (item("reward_weight", reward="keep_clear"), "fn.args.iterations", "set either"),
        (
            item("reward_weight", reward="keep_clear", increment=1, iterations={"0": 1}),
            "fn.args.iterations",
            "set either",
        ),
        (item("reward_weight", reward="keep_clear", iterations={}), "fn.args.iterations", "at least one"),
        (
            item("reward_weight", reward="keep_clear", iterations={"0": 1}, limit=2),
            "fn.args.limit",
            "only for an 'increment'",
        ),
        (
            item("reward_weight", reward="keep_clear", iterations={"soon": 1}),
            "fn.args.iterations",
            "'soon' must be a whole number",
        ),
        (
            item("fn_param", target=SHOVE, param="strength", increment=1),
            "fn.args.param",
            "no param 'strength'",
        ),
        (
            item("fn_param", target={"$fn": "rewards.base_height"}, param="target_height", increment=1),
            "fn.args.target",
            "'$ref'",
        ),
        (
            item("fn_param", target={"$ref": "events.on_interval.gone"}, param="force", increment=1),
            "fn.args.target",
            "isn't in the spec",
        ),
        # This event is copied for each obstacle
        (
            item("fn_param", target={"$ref": "events.on_reset.obstacles"}, param="z", increment=1),
            "fn.args.target",
            "once for each object",
        ),
        (
            item("terrain_level", terrain_manager=TERRAIN, promote=GOOD, start_level=7),
            "fn.args.start_level",
            "no subterrain has level 7",
        ),
        (
            item("terrain_level", terrain_manager=TERRAIN, promote=WRONG_REWARD),
            "fn.args.promote.args.reward",
            "no reward 'gone'",
        ),
        (
            {**item("reward_weight", reward="keep_clear", increment=1), "cooldown_iterations": 5},
            "cooldown_iterations",
            "needs a 'when'",
        ),
        (
            {**item("terrain_level", GOOD, terrain_manager=TERRAIN, promote=GOOD), "cooldown_iterations": 5},
            "cooldown_iterations",
            "runs when episodes end",
        ),
        (item("reward_weight", WRONG_REWARD, reward="keep_clear", increment=1), "when.args.reward", "no reward 'gone'"),
    ],
)  # fmt: skip
def test_curriculum_mistakes(everything, registry, added, where, message):
    curriculum_items(everything)["added"] = added
    problems = [str(error) for error in validate(Spec.from_dict(everything), registry)]
    found = [p for p in problems if f".cfg.added.{where}: " in p and message in p]
    assert found, problems


VELOCITY = {"$ref": "velocity_command"}


@pytest.fixture
def named_ranges(everything) -> dict:
    """The full spec, with a command whose range has names."""
    everything["managers"].append(
        {
            "id": "velocity_command",
            "class": "VelocityCommandManager",
            "args": {"range": {"lin_vel_x": [-1, 1], "lin_vel_y": [0, 0], "ang_vel_z": [-1, 1]}},
        }
    )  # fmt: skip
    return everything


@pytest.mark.parametrize(
    "args, param, message",
    [
        ({"iterations": {"0": {"nope": [0, 1]}}}, "iterations", "has no ['nope']"),
        ({"iterations": {"0": [0, 1]}}, "iterations", "needs them too"),
        ({"increment": 0.1}, "increment", "needs them too"),
        (
            {"increment": {"lin_vel_x": 0.1}, "limit": {"ang_vel_z": 1}},
            "limit",
            "has no increment",
        ),
    ],
)
def test_command_ranges_need_the_commands_names(
    named_ranges, registry, args, param, message
):
    added = item("command_range", command=VELOCITY, **args)
    curriculum_items(named_ranges)["added"] = added
    [error] = validate(Spec.from_dict(named_ranges), registry)
    assert f"fn.args.{param}" in str(error) and message in str(error)


def test_a_command_range_with_the_right_names_is_valid(named_ranges, registry):
    added = item(
        "command_range",
        command=VELOCITY,
        increment={"lin_vel_x": 0.1},
        limit={"lin_vel_x": 2},
    )
    curriculum_items(named_ranges)["added"] = added
    assert validate(Spec.from_dict(named_ranges), registry) == []


@pytest.mark.parametrize(
    "args, message",
    [
        ({"target": SHOVE, "param": ["force"]}, "must be a param's name"),
        ({"target": {"$ref": ["a"]}, "param": "force"}, "must be a name"),
        ({"target": SHOVE, "param": "entity"}, "an increment needs a number"),
    ],
)
def test_fn_param_arguments_of_the_wrong_kind(everything, registry, args, message):
    curriculum_items(everything)["added"] = item("fn_param", **args, increment=1)
    problems = [str(error) for error in validate(Spec.from_dict(everything), registry)]
    assert any(message in problem for problem in problems), problems


@pytest.mark.parametrize("level", [None, "1", [1], 1.5, True])
def test_a_terrain_level_has_to_be_a_whole_number(everything, registry, level):
    everything["scene"]["terrain"]["grid"][0][1]["level"] = level
    problems = [str(error) for error in validate(Spec.from_dict(everything), registry)]
    assert any("must be a whole number" in problem for problem in problems), problems


def test_a_startup_event_cant_use_the_curriculum(everything, registry):
    events = next(m for m in everything["managers"] if m["class"] == "EventManager")
    level = events["args"]["on_reset"].pop("level")
    events["args"]["on_startup"]["level"] = level
    [error] = validate(Spec.from_dict(everything), registry)
    assert "move this to 'on_reset'" in str(error)


def test_a_terrain_condition_has_to_take_the_environments(everything, registry):
    """terrain_level asks its conditions about each environment."""
    promote = {"$fn": "rewards.terminated"}
    fn = curriculum_items(everything)["terrain"]["fn"]
    fn["args"]["promote"] = promote
    [error] = validate(Spec.from_dict(everything), registry)
    assert "has to take 'envs_idx'" in str(error)


def test_an_items_name_cant_have_a_dot(everything, registry):
    curriculum_items(everything)["push.harder"] = item(
        "reward_weight", reward="keep_clear", increment=1
    )
    [error] = validate(Spec.from_dict(everything), registry)
    assert "can't have a '.'" in str(error)


def test_an_increment_of_a_whole_number_stays_whole(registry):
    functions = {"terminations.cfg.fall": {"$fn": "terminations.bad_orientation"}}
    args = {"target": {"$ref": "terminations.cfg.fall"}, "param": "grace_steps"}
    info = registry.function("curriculum.fn_param")
    params = typed_params(info, args, functions, registry)
    amounts = {"increment": 1, "limit": 5}
    decoded = Resolver(registry, {}, num_envs=1).args(amounts, params, "fn")
    assert [type(value) for value in decoded.values()] == [int, int]


def test_terrain_levels_need_subterrains_with_levels(everything, registry):
    del everything["scene"]["terrain"]["grid"][0][1]["level"]
    [error] = validate(Spec.from_dict(everything), registry)
    assert "the same 'level'" in str(error)


def test_terrain_levels_need_the_managers_layout(everything, registry):
    terrain = next(m for m in everything["managers"] if m["id"] == "terrain_manager")
    terrain["args"] = {}
    [error] = validate(Spec.from_dict(everything), registry)
    assert "set the 'layout' of 'terrain_manager'" in str(error)


def test_managers_that_share_functions_arent_a_cycle(everything):
    """The curriculum changes an event, and another event reads the curriculum's level."""
    order = manager_order(Spec.from_dict(everything))
    assert set(order) == {manager["id"] for manager in everything["managers"]}


def test_functions_that_refer_to_each_other_are_a_cycle(everything, registry):
    items = curriculum_items(everything)
    items["first"] = item("fn_param", target={"$ref": "curriculum.cfg.second"}, param="limit", increment=1)  # fmt: skip
    items["second"] = item("fn_param", target={"$ref": "curriculum.cfg.first"}, param="limit", increment=1)  # fmt: skip
    problems = [str(error) for error in validate(Spec.from_dict(everything), registry)]
    assert any("cycle" in problem for problem in problems)


def test_a_manager_in_a_cycle_isnt_ordered(everything):
    items = curriculum_items(everything)
    items["first"] = item("fn_param", target={"$ref": "curriculum.cfg.first"}, param="limit", increment=1)  # fmt: skip
    with pytest.raises(SpecError, match="cycle"):
        manager_order(Spec.from_dict(everything))


def test_terrain_levels_need_subterrains(everything, registry):
    everything["scene"]["terrain"] = {"type": "plane"}
    problems = [str(error) for error in validate(Spec.from_dict(everything), registry)]
    assert any("made of subterrains" in problem for problem in problems), problems


def test_a_function_and_its_method_arent_interchangeable(everything, registry):
    method = {"$ref": "curriculum.cfg.terrain.subterrain"}
    curriculum_items(everything)["added"] = item(
        "fn_param", target=method, param="limit", increment=1
    )
    events = next(m for m in everything["managers"] if m["class"] == "EventManager")
    level = events["args"]["on_reset"]["level"]["fn"]["args"]
    level["subterrain"] = {"$ref": "curriculum.cfg.terrain"}
    problems = [str(error) for error in validate(Spec.from_dict(everything), registry)]
    refused = [problem for problem in problems if "can't be used here" in problem]
    assert len(refused) == 2, problems
