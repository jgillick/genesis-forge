"""What validation finds in a spec's curriculum."""

import pytest

from genesis_forge.spec import Spec, SpecError, validate
from genesis_forge.spec.refs import manager_order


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
