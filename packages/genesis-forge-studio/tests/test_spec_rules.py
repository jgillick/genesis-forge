"""
The rules for a spec that the studio's forms have a copy of, in TypeScript. ``spec_rules.json`` says
what they are, and specRules.test.ts checks the forms against the same file.
"""

import json
from pathlib import Path

import pytest

from genesis_forge.spec import Registry, Spec
from genesis_forge.spec.curriculum_checks import CurriculumChecks
from genesis_forge.spec.refs import item_functions

RULES = json.loads(Path(__file__).with_name("spec_rules.json").read_text())


@pytest.fixture(scope="module")
def registry() -> Registry:
    return Registry()


@pytest.fixture(scope="module")
def spec() -> Spec:
    return Spec.from_dict(
        {
            "schema_version": 1,
            "name": "go2",
            "scene": {"robot": {"file": "go2.urdf"}},
            "managers": RULES["managers"],
        }
    )


@pytest.fixture(scope="module")
def refused(registry: Registry, spec: Spec):
    """The arguments of a function that the server finds a problem with."""
    checks = CurriculumChecks(spec, registry, item_functions(spec))

    def refused(fn: str, args: dict) -> set[str]:
        problems = checks.function_problems(registry.function(fn), args)
        return {param for _, param in problems}

    return refused


def test_the_catalog(registry: Registry):
    """If this fails, a function changed. Copy its new entry from the catalog to the file."""
    catalog = json.loads(json.dumps(registry.to_dict()["functions"]))
    names = {
        name
        for name, info in catalog.items()
        if info["category"] in ("curriculum", "condition")
    }
    assert names <= set(RULES["functions"])
    assert {name: catalog[name] for name in RULES["functions"]} == RULES["functions"]


def test_the_names_of_the_item_functions(spec: Spec):
    assert list(item_functions(spec)) == RULES["item_refs"]


@pytest.mark.parametrize("rule", RULES["choices"], ids=lambda rule: rule["fn"])
def test_the_choices_are_accepted_and_nothing_else(refused, rule: dict):
    param = rule["param"]
    for choice in rule["choices"]:
        assert param not in refused(rule["fn"], {**rule["args"], param: choice})
    assert param in refused(rule["fn"], {**rule["args"], param: "nope"})


def test_the_names_in_a_commands_values(refused):
    rule = RULES["range_names"]

    def is_refused(value: dict) -> bool:
        args = {**rule["args"], "iterations": {"0": value}}
        return "iterations" in refused(rule["fn"], args)

    assert not is_refused({name: [0.0, 1.0] for name in rule["names"]})
    assert is_refused({"nope": [0.0, 1.0]})


@pytest.mark.parametrize("rule", RULES["left_out"], ids=lambda rule: rule["set"])
def test_the_settings_that_dont_go_together(refused, rule: dict):
    values = {"iterations": {"0": 1.0}, "increment": 0.1, "limit": 2.0}
    args = {"reward": "height", rule["set"]: rule["value"]}
    assert refused("curriculum.reward_weight", args) == set()
    for name in rule["left_out"]:
        both = {**args, name: values[name]}
        assert refused("curriculum.reward_weight", both)


@pytest.mark.parametrize("rule", RULES["wandb"], ids=lambda rule: str(rule["cfg"]))
def test_which_configs_log_to_wandb(rule: dict):
    training = {"num_envs": 1, "max_iterations": 1, "cfg": rule["cfg"]}
    data = {
        "schema_version": 1,
        "name": "go2",
        "scene": {"robot": {"file": "go2.urdf"}},
        "training": training,
    }
    assert Spec.from_dict(data).training.logs_to_wandb is rule["logs"]
