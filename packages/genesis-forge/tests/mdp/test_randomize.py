"""Numerical behavior of the domain randomizers in genesis_forge.mdp.randomize.

Uses a FakeEntity, so no Genesis scene is built. What matters here is that none of
these accumulate: running one twice lands in the same distribution rather than
drifting further from the robot model.
"""

from types import SimpleNamespace

import pytest
import torch
from helpers import built

from genesis_forge.mdp import randomize


class FakeLink:
    def __init__(self, idx_local, name):
        self.idx_local = idx_local
        self.name = name


class FakeSolver:
    """Just the flag the randomizers check before writing per-environment link info."""

    def __init__(self, is_links_info_batched=True):
        self.is_links_info_batched = is_links_info_batched


class FakeSolver13:
    """A genesis 1.3 solver, which keeps the flag on the options it was built with."""

    def __init__(self, batch_links_info=True):
        self._options = SimpleNamespace(batch_links_info=batch_links_info)


class FakeEntity:
    def __init__(
        self,
        link_names=("base", "left_foot", "right_foot"),
        mass=None,
        batch_links_info=True,
    ):
        self.solver = FakeSolver(batch_links_info)
        self.links = [FakeLink(i, name) for i, name in enumerate(link_names)]
        self._mass = (
            mass
            if mass is not None
            else torch.arange(1.0, len(self.links) + 1.0)  # 1, 2, 3, ...
        )
        self.friction_calls = []
        self.mass_calls = []
        self.com_calls = []

    def get_links_inertial_mass(self, links_idx_local=None):
        if links_idx_local is None:
            return self._mass
        return self._mass[links_idx_local]

    def set_friction_ratio(self, friction_ratio, links_idx_local, envs_idx):
        self.friction_calls.append(
            (friction_ratio.clone(), list(links_idx_local), list(envs_idx))
        )

    def set_links_inertial_mass(self, inertial_mass, links_idx_local, envs_idx):
        # Persist it, so a randomizer that re-read the current mass on every call
        # would actually drift here and fail the non-accumulation test.
        self._mass = self._mass.clone()
        self._mass[links_idx_local] = inertial_mass[0]
        self.mass_calls.append(
            (inertial_mass.clone(), list(links_idx_local), list(envs_idx))
        )

    def set_COM_shift(self, com_shift, links_idx_local, envs_idx):
        self.com_calls.append(
            (com_shift.clone(), list(links_idx_local), list(envs_idx))
        )


"""
Link selection, shared by all four
"""


def test_the_entity_defaults_to_the_env_robot(env):
    """Almost every config randomizes the robot, so naming no entity resolves to it."""
    robot = FakeEntity()
    env.robot = robot

    fn = built(randomize.friction(link_names=".*_foot", ratio_range=(0.8, 1.2)), env)

    assert fn._entity is robot


def test_a_pattern_selects_the_matching_links(env):
    entity = FakeEntity()
    fn = built(
        randomize.friction(link_names=".*_foot", ratio_range=(0.8, 1.2), entity=entity),
        env,
    )

    fn(env, env.all_envs_idx)

    _, links_idx, _ = entity.friction_calls[0]
    assert links_idx == [1, 2]
    assert fn.num_links == 2


def test_a_list_of_patterns_selects_every_match(env):
    entity = FakeEntity()
    fn = built(
        randomize.friction(
            link_names=["base", ".*_foot"], ratio_range=(0.8, 1.2), entity=entity
        ),
        env,
    )

    fn(env, env.all_envs_idx)

    _, links_idx, _ = entity.friction_calls[0]
    assert links_idx == [0, 1, 2]


def test_a_pattern_matching_nothing_is_rejected_at_build(env):
    fn = randomize.friction(
        link_names="nonexistent", ratio_range=(0.8, 1.2), entity=FakeEntity()
    )

    with pytest.raises(ValueError, match="No links found with name/pattern"):
        built(fn, env, entity=FakeEntity())


def test_the_entity_defaults_to_the_environments_robot(env):
    entity = FakeEntity()
    env.robot = entity
    fn = built(randomize.friction(ratio_range=(0.8, 1.2), entity=env.robot), env)

    fn(env, env.all_envs_idx)

    assert len(entity.friction_calls) == 1


def test_a_bad_range_is_rejected(env):
    entity = FakeEntity()
    fn = built(randomize.link_com(offset_range=(1.0, 0.0), entity=entity), env)

    with pytest.raises(ValueError, match="min <= max"):
        fn(env, env.all_envs_idx)


"""
friction
"""


def test_friction_samples_a_ratio_per_env_within_the_range(env):
    entity = FakeEntity()
    fn = built(
        randomize.friction(link_names=".*_foot", ratio_range=(0.7, 1.3), entity=entity),
        env,
    )

    fn(env, env.all_envs_idx)

    ratio, _, envs_idx = entity.friction_calls[0]
    assert ratio.shape == (env.num_envs, 2)
    assert ((ratio >= 0.7) & (ratio <= 1.3)).all()
    assert envs_idx == [0, 1, 2, 3]


def test_friction_is_shared_across_links_by_default(env):
    """A set of feet on one floor usually wants one coefficient, not one each."""
    entity = FakeEntity()
    fn = built(
        randomize.friction(link_names=".*_foot", ratio_range=(0.5, 1.5), entity=entity),
        env,
    )

    fn(env, env.all_envs_idx)

    ratio, _, _ = entity.friction_calls[0]
    assert torch.equal(ratio[:, 0], ratio[:, 1])
    # ...but the environments differ from each other
    assert len(ratio[:, 0].unique()) > 1


def test_friction_can_vary_per_link(env):
    entity = FakeEntity()
    fn = built(
        randomize.friction(
            link_names=".*_foot", ratio_range=(0.5, 1.5), per_link=True, entity=entity
        ),
        env,
    )

    fn(env, env.all_envs_idx)

    ratio, _, _ = entity.friction_calls[0]
    assert not torch.equal(ratio[:, 0], ratio[:, 1])


def test_friction_does_not_accumulate(env):
    """It writes a ratio against the model's friction, so two calls both stay in range
    rather than compounding into it."""
    entity = FakeEntity()
    fn = built(
        randomize.friction(link_names=".*_foot", ratio_range=(0.7, 1.3), entity=entity),
        env,
    )

    fn(env, env.all_envs_idx)
    fn(env, env.all_envs_idx)

    first, _, _ = entity.friction_calls[0]
    second, _, _ = entity.friction_calls[1]
    assert not torch.equal(first, second)  # actually resampled
    assert ((second >= 0.7) & (second <= 1.3)).all()


"""
link_mass
"""


def test_link_mass_scales_the_models_model_mass(env):
    entity = FakeEntity(mass=torch.tensor([10.0, 2.0, 2.0]))
    fn = built(
        randomize.link_mass(link_names="base", scale_range=(0.9, 1.1), entity=entity),
        env,
    )

    fn(env, env.all_envs_idx)

    mass, links_idx, _ = entity.mass_calls[0]
    assert links_idx == [0]
    assert mass.shape == (env.num_envs, 1)
    assert ((mass >= 9.0) & (mass <= 11.0)).all()


def test_link_mass_does_not_accumulate(env):
    """The regression this guards: scaling what was last written instead of the model's
    mass walks the robot heavier (or lighter) on every call. microduck lost months of
    runs to the equivalent bug in a center-of-mass randomizer."""
    entity = FakeEntity(mass=torch.tensor([10.0, 2.0, 2.0]))
    fn = built(
        randomize.link_mass(link_names="base", scale_range=(1.4, 1.5), entity=entity),
        env,
    )

    for _ in range(5):
        fn(env, env.all_envs_idx)

    # Were it compounding, 1.4^5 = 5.4x by now
    for mass, _, _ in entity.mass_calls:
        assert ((mass >= 14.0) & (mass <= 15.0)).all()


def test_link_mass_keeps_the_model_mass_across_a_param_change(env):
    """A rebuild must not re-read masses this function has already scaled."""
    entity = FakeEntity(mass=torch.tensor([10.0, 2.0, 2.0]))
    fn = built(
        randomize.link_mass(link_names="base", scale_range=(1.4, 1.5), entity=entity),
        env,
    )
    fn(env, env.all_envs_idx)
    entity._mass = torch.tensor([99.0, 2.0, 2.0])  # as a scaled read-back would look

    fn.scale_range = (0.5, 0.6)  # triggers a rebuild
    fn(env, env.all_envs_idx)

    mass, _, _ = entity.mass_calls[-1]
    assert ((mass >= 5.0) & (mass <= 6.0)).all()


"""
link_mass_shift
"""


class FakeEntityWithMassShift:
    """An entity on a Genesis version that takes a shift from the model's mass."""

    def __init__(self, link_names=("base", "left_foot", "right_foot")):
        self.solver = FakeSolver(True)
        self.links = [FakeLink(i, name) for i, name in enumerate(link_names)]
        self.mass_shift_calls = []

    def set_mass_shift(self, mass_shift, links_idx_local, envs_idx):
        self.mass_shift_calls.append(
            (mass_shift.clone(), list(links_idx_local), list(envs_idx))
        )


def test_link_mass_shift_samples_within_the_range_for_each_link(env):
    entity = FakeEntityWithMassShift()
    fn = built(
        randomize.link_mass_shift(
            link_names=".*_foot", mass_range=(-1.0, 1.0), entity=entity
        ),
        env,
    )

    fn(env, [0, 1])

    shift, links_idx, envs_idx = entity.mass_shift_calls[0]
    assert links_idx == [1, 2]
    assert envs_idx == [0, 1]
    assert shift.shape == (2, 2)
    assert torch.all(shift >= -1.0) and torch.all(shift <= 1.0)


def test_link_mass_shift_can_share_one_shift_across_links(env):
    entity = FakeEntityWithMassShift()
    fn = built(
        randomize.link_mass_shift(
            link_names=".*_foot", mass_range=(-1.0, 1.0), per_link=False, entity=entity
        ),
        env,
    )

    fn(env, env.all_envs_idx)

    shift, _, _ = entity.mass_shift_calls[0]
    assert torch.equal(shift[:, 0], shift[:, 1])


def test_link_mass_shift_draws_fresh_values_on_each_call(env):
    """Regression guard: the shift used to be sliced out of a persistent buffer via
    advanced indexing, which writes to a copy and silently no-ops the randomization."""
    entity = FakeEntityWithMassShift()
    fn = built(
        randomize.link_mass_shift(
            link_names="base", mass_range=(-1.0, 1.0), entity=entity
        ),
        env,
    )

    fn(env, env.all_envs_idx)
    fn(env, env.all_envs_idx)

    first, _, _ = entity.mass_shift_calls[0]
    second, _, _ = entity.mass_shift_calls[1]
    assert not torch.equal(first, second)


def test_link_mass_shift_skips_calls_until_enough_steps_pass(env):
    entity = FakeEntityWithMassShift()
    fn = built(
        randomize.link_mass_shift(
            link_names="base",
            mass_range=(-1.0, 1.0),
            min_step_count_between_reset=10,
            entity=entity,
        ),
        env,
    )

    fn(env, [0, 1, 2, 3])  # step 0, the first call always runs
    for step, env_id in [(5, 1), (9, 2), (10, 3), (15, 0), (20, 2)]:
        env.step_count = step
        fn(env, [env_id])

    assert [envs_idx for _, _, envs_idx in entity.mass_shift_calls] == [
        [0, 1, 2, 3],
        [3],
        [2],
    ]


def test_link_mass_shift_param_change_does_not_reset_the_skip_timer(env):
    """A curriculum changing mass_range rebuilds the function, which must not let the
    next reset change the mass early."""
    entity = FakeEntityWithMassShift()
    fn = built(
        randomize.link_mass_shift(
            link_names="base",
            mass_range=(-1.0, 1.0),
            min_step_count_between_reset=10,
            entity=entity,
        ),
        env,
    )
    fn(env, [0])

    fn.mass_range = (-2.0, 2.0)
    env.step_count = 5
    fn(env, [1])

    assert len(entity.mass_shift_calls) == 1


@pytest.mark.parametrize("value", [-1, 1.5, "10"])
def test_link_mass_shift_rejects_an_invalid_min_step_count(env, value):
    fn = randomize.link_mass_shift(
        link_names="base",
        mass_range=(-1.0, 1.0),
        min_step_count_between_reset=value,
        entity=FakeEntity(),
    )

    with pytest.raises(ValueError, match="min_step_count_between_reset"):
        built(fn, env, entity=FakeEntityWithMassShift())


"""
link_com
"""


def test_link_com_shifts_within_the_range_on_every_axis(env):
    entity = FakeEntity()
    fn = built(
        randomize.link_com(link_names=".*_foot", offset_range=0.02, entity=entity),
        env,
    )

    fn(env, env.all_envs_idx)

    shift, links_idx, _ = entity.com_calls[0]
    assert links_idx == [1, 2]
    assert shift.shape == (env.num_envs, 2, 3)
    assert (shift.abs() <= 0.02).all()


def test_link_com_takes_an_explicit_min_max(env):
    entity = FakeEntity()
    fn = built(
        randomize.link_com(link_names="base", offset_range=(0.01, 0.03), entity=entity),
        env,
    )

    fn(env, env.all_envs_idx)

    shift, _, _ = entity.com_calls[0]
    assert ((shift >= 0.01) & (shift <= 0.03)).all()


def test_link_com_does_not_accumulate(env):
    """Genesis takes a shift from the model's center of mass, so each call replaces the
    shift rather than adding to it."""
    entity = FakeEntity()
    fn = built(
        randomize.link_com(link_names="base", offset_range=(0.01, 0.02), entity=entity),
        env,
    )

    for _ in range(5):
        fn(env, env.all_envs_idx)

    for shift, _, _ in entity.com_calls:
        assert ((shift >= 0.01) & (shift <= 0.02)).all()


def test_randomizers_only_touch_the_envs_they_are_given(env):
    entity = FakeEntity()
    fn = built(
        randomize.link_com(link_names="base", offset_range=0.01, entity=entity), env
    )

    fn(env, torch.tensor([1, 3]))

    shift, _, envs_idx = entity.com_calls[0]
    assert envs_idx == [1, 3]
    assert shift.shape == (2, 1, 3)


"""
Genesis 1.4 renamed the mass accessors and made the center of mass absolute rather than
a shift, so the randomizers go through the shims in genesis_forge.utils. FakeEntity
above is the pre-1.4 API; this one is 1.4's.
"""


class FakeEntity14:
    """An entity with the Genesis >= 1.4 mass and center-of-mass API."""

    def __init__(
        self,
        link_names=("base", "left_foot", "right_foot"),
        mass=None,
        com=None,
        batch_links_info=True,
    ):
        self.solver = FakeSolver(batch_links_info)
        self.links = [FakeLink(i, name) for i, name in enumerate(link_names)]
        n = len(self.links)
        self._mass = mass if mass is not None else torch.arange(1.0, n + 1.0)
        # A model whose links put their center of mass somewhere other than the origin
        self._com = (
            com if com is not None else torch.arange(1.0, n * 3 + 1.0).reshape(n, 3)
        )
        self.friction_calls = []
        self.mass_calls = []
        self.com_calls = []

    def get_links_mass(self, links_idx_local=None):
        if links_idx_local is None:
            return self._mass
        # A batched scene carries a row per environment, so the links are the last axis
        if self._mass.dim() == 2:
            return self._mass[:, links_idx_local]
        return self._mass[links_idx_local]

    def get_links_COM(self, links_idx_local=None):
        if links_idx_local is None:
            return self._com
        if self._com.dim() == 3:
            return self._com[:, links_idx_local]
        return self._com[links_idx_local]

    def set_friction_ratio(self, friction_ratio, links_idx_local, envs_idx):
        self.friction_calls.append(
            (friction_ratio.clone(), list(links_idx_local), list(envs_idx))
        )

    def set_links_mass(self, mass, links_idx_local, envs_idx):
        # Persist it, the way set_links_COM does. Without this, the non-accumulation
        # test passes even for a randomizer that re-reads the current mass every call.
        self._mass = self._mass.clone()
        if self._mass.dim() == 2:
            # A batched scene keeps a row per environment, so only the given rows change
            rows = torch.as_tensor(envs_idx, dtype=torch.long).reshape(-1, 1)
            cols = torch.as_tensor(links_idx_local, dtype=torch.long).reshape(1, -1)
            self._mass[rows, cols] = mass
        else:
            self._mass[links_idx_local] = mass[0]
        self.mass_calls.append((mass.clone(), list(links_idx_local), list(envs_idx)))

    def set_links_COM(self, com, links_idx_local, envs_idx):
        # Absolute, so a randomizer that read it back would compound
        self._com = self._com.clone()
        if self._com.dim() == 3:
            self._com[:, links_idx_local] = com[0]
        else:
            self._com[links_idx_local] = com[0]
        self.com_calls.append((com.clone(), list(links_idx_local), list(envs_idx)))


def test_link_mass_scales_the_model_mass_on_genesis_14(env):
    entity = FakeEntity14(mass=torch.tensor([10.0, 2.0, 2.0]))
    fn = built(
        randomize.link_mass(link_names="base", scale_range=(0.9, 1.1), entity=entity),
        env,
    )

    fn(env, env.all_envs_idx)

    mass, links_idx, _ = entity.mass_calls[0]
    assert links_idx == [0]
    assert ((mass >= 9.0) & (mass <= 11.0)).all()


def test_link_com_offsets_the_models_com_on_genesis_14(env):
    """1.4 sets the center of mass outright, so the offset has to land on top of the
    model's own value rather than replacing it."""
    com = torch.tensor([[0.5, -0.5, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    entity = FakeEntity14(com=com)
    fn = built(
        randomize.link_com(link_names="base", offset_range=(0.01, 0.02), entity=entity),
        env,
    )

    fn(env, env.all_envs_idx)

    written, links_idx, _ = entity.com_calls[0]
    assert links_idx == [0]
    offset = written - com[0]
    assert ((offset >= 0.01) & (offset <= 0.02)).all()


def test_link_com_does_not_accumulate_on_genesis_14(env):
    """The regression this guards: with an absolute setter, reading the value back
    before each call walks the center of mass away from the model."""
    com = torch.tensor([[0.5, -0.5, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    entity = FakeEntity14(com=com.clone())
    fn = built(
        randomize.link_com(link_names="base", offset_range=(0.01, 0.02), entity=entity),
        env,
    )

    for _ in range(5):
        fn(env, env.all_envs_idx)

    # Were it compounding, the fifth write would be 0.05-0.10 off the model
    for written, _, _ in entity.com_calls:
        offset = written - com[0]
        assert ((offset >= 0.01) & (offset <= 0.02)).all()


def test_link_mass_does_not_accumulate_on_genesis_14(env):
    entity = FakeEntity14(mass=torch.tensor([10.0, 2.0, 2.0]))
    fn = built(
        randomize.link_mass(link_names="base", scale_range=(1.4, 1.5), entity=entity),
        env,
    )

    for _ in range(5):
        fn(env, env.all_envs_idx)

    for mass, _, _ in entity.mass_calls:
        assert ((mass >= 14.0) & (mass <= 15.0)).all()


"""
Rebuilding onto a different link set
"""


def test_link_mass_rereads_the_model_value_when_link_names_changes(env):
    """`link_names` is a declared param, so assigning it re-runs build(). The captured
    model value describes the old links, and reusing it writes one link's mass onto a
    different set, broadcasting silently with no exception to notice."""
    entity = FakeEntity14(mass=torch.tensor([10.0, 2.0, 3.0]))
    fn = built(
        randomize.link_mass(link_names="base", scale_range=(1.0, 1.0), entity=entity),
        env,
    )
    assert torch.equal(fn._model_mass, torch.tensor([10.0]))

    fn.link_names = ".*_foot"

    assert torch.equal(fn._model_mass, torch.tensor([2.0, 3.0]))

    fn(env, env.all_envs_idx)
    mass, links_idx, _ = entity.mass_calls[-1]
    assert links_idx == [1, 2]
    assert torch.allclose(mass, torch.tensor([[2.0, 3.0]] * env.num_envs))


def test_link_com_rereads_the_model_value_when_link_names_changes(env):
    com = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    entity = FakeEntity14(com=com.clone())
    fn = built(
        randomize.link_com(link_names="base", offset_range=(0.0, 0.0), entity=entity),
        env,
    )
    assert torch.equal(fn._model_com, com[:1])

    fn.link_names = ".*_foot"

    assert torch.equal(fn._model_com, com[1:])


"""
batch_links_info
"""


def test_link_mass_requires_batched_links_info(env):
    """Genesis sanitizes the write against batch_links_info, so an unbatched scene gets
    a shape error from inside the solver. Name the option instead."""
    entity = FakeEntity14(batch_links_info=False)

    with pytest.raises(ValueError, match="batch_links_info=True"):
        built(randomize.link_mass(link_names="base", entity=entity), env)


def test_link_com_requires_batched_links_info_on_genesis_14(env):
    entity = FakeEntity14(batch_links_info=False)

    with pytest.raises(ValueError, match="batch_links_info=True"):
        built(randomize.link_com(link_names="base", entity=entity), env)


def test_link_com_allows_unbatched_links_info_where_genesis_takes_a_shift(env):
    """Genesis < 1.4 takes a shift, which lands in per-environment state whether or not
    link info is batched, so requiring the option there would reject a working scene."""
    entity = FakeEntity(batch_links_info=False)

    fn = built(
        randomize.link_com(link_names="base", offset_range=0.01, entity=entity), env
    )
    fn(env, env.all_envs_idx)

    assert len(entity.com_calls) == 1


"""
Batched models
"""


def test_link_mass_scales_environment_zeros_row_of_a_batched_model(env):
    """A batched scene hands back a mass per environment. The model value has to come from
    one row, not the whole matrix, or the scale lands on the wrong shape."""
    mass = torch.stack([torch.tensor([10.0, 2.0, 3.0])] * env.num_envs)
    mass[1:] = 99.0  # only row 0 is the model's own
    entity = FakeEntity14(mass=mass)

    fn = built(
        randomize.link_mass(link_names="base", scale_range=(1.0, 1.0), entity=entity),
        env,
    )

    assert torch.equal(fn._model_mass, torch.tensor([10.0]))
    fn(env, env.all_envs_idx)
    written, _, _ = entity.mass_calls[-1]
    assert torch.allclose(written, torch.full((env.num_envs, 1), 10.0))


def test_link_com_offsets_environment_zeros_row_of_a_batched_model(env):
    com = torch.zeros((env.num_envs, 3, 3))
    com[0, 0] = torch.tensor([0.5, -0.5, 1.0])
    com[1:] = 99.0
    entity = FakeEntity14(com=com)

    fn = built(
        randomize.link_com(link_names="base", offset_range=(0.01, 0.02), entity=entity),
        env,
    )

    assert torch.equal(fn._model_com, torch.tensor([[0.5, -0.5, 1.0]]))
    fn(env, env.all_envs_idx)
    written, _, _ = entity.com_calls[-1]
    offset = written - torch.tensor([0.5, -0.5, 1.0])
    assert ((offset >= 0.01) & (offset <= 0.02)).all()


"""
Composing with the per-reset mass randomizer
"""


def test_a_startup_scale_and_a_per_reset_shift_compose(env):
    """`randomize.link_mass` runs once at startup and `randomize.link_mass_shift` on
    every reset. The manager builds its reset items before it runs the startup ones, so
    a shift that captured the base mass at build would hold the model's own mass and
    every reset would write over the startup scale instead of on top of it."""
    entity = FakeEntity14(mass=torch.tensor([10.0, 2.0, 3.0]))

    shift = built(
        randomize.link_mass_shift(
            link_names="base", mass_range=(1.0, 1.0), entity=entity
        ),
        env,
    )
    scale = built(
        randomize.link_mass(link_names="base", scale_range=(2.0, 2.0), entity=entity),
        env,
    )
    scale(env, env.all_envs_idx)

    shift(env, env.all_envs_idx)

    written, links_idx, _ = entity.mass_calls[-1]
    assert links_idx == [0]
    assert torch.allclose(written, torch.full((env.num_envs, 1), 21.0))


def test_the_per_reset_shift_does_not_accumulate_across_resets(env):
    """Reading the base mass late must not mean reading it again every call. The
    shift is absolute against the base, not a step away from wherever it last landed."""
    entity = FakeEntity14(mass=torch.tensor([10.0, 2.0, 3.0]))
    shift = built(
        randomize.link_mass_shift(
            link_names="base", mass_range=(1.0, 1.0), entity=entity
        ),
        env,
    )

    shift(env, env.all_envs_idx)
    shift(env, env.all_envs_idx)

    for written, _, _ in entity.mass_calls:
        assert torch.allclose(written, torch.full((env.num_envs, 1), 11.0))


"""
Genesis 1.3, which keeps the batching flag on the solver's options
"""


def test_link_mass_builds_against_a_genesis_13_solver(env):
    """Genesis 1.3 keeps the flag on the solver's options rather than on the solver, so
    the check has to probe for the 1.4 attribute instead of reading it."""
    entity = FakeEntity()
    entity.solver = FakeSolver13()

    fn = built(
        randomize.link_mass(link_names="base", scale_range=(1.0, 1.0), entity=entity),
        env,
    )
    fn(env, env.all_envs_idx)

    assert entity.mass_calls


def test_link_mass_requires_batched_links_info_on_genesis_13(env):
    entity = FakeEntity()
    entity.solver = FakeSolver13(batch_links_info=False)

    with pytest.raises(ValueError, match="batch_links_info=True"):
        built(randomize.link_mass(link_names="base", entity=entity), env)


def test_the_per_reset_shift_keeps_each_environments_mass(env):
    """A startup `randomize.link_mass` leaves every environment with its own scaled
    mass, so the shift adds to each environment's own baseline, not environment
    zero's."""
    mass = torch.stack([torch.tensor([10.0, 2.0, 3.0])] * env.num_envs)
    for i in range(env.num_envs):
        mass[i, 0] = 10.0 * (i + 1)  # as a per-environment startup scale leaves it
    entity = FakeEntity14(mass=mass)

    shift = built(
        randomize.link_mass_shift(
            link_names="base", mass_range=(1.0, 1.0), entity=entity
        ),
        env,
    )
    shift(env, env.all_envs_idx)

    written, links_idx, _ = entity.mass_calls[-1]
    assert links_idx == [0]
    expected = torch.tensor([[10.0 * (i + 1) + 1.0] for i in range(env.num_envs)])
    assert torch.allclose(written, expected)


def test_link_mass_does_not_rescale_its_own_write_when_link_names_changes(env):
    """The model value is read from the entity once and sliced. Reading it again on a
    link change would pick up the mass this randomizer already wrote, for the links the
    old and new sets share, and scale a scaled mass."""
    entity = FakeEntity14(mass=torch.tensor([10.0, 2.0, 3.0]))
    fn = built(
        randomize.link_mass(link_names="base", scale_range=(2.0, 2.0), entity=entity),
        env,
    )
    fn(env, env.all_envs_idx)  # the entity's base link now holds 20.0

    fn.link_names = ".*"  # the base link is in both sets

    fn(env, env.all_envs_idx)
    mass, links_idx, _ = entity.mass_calls[-1]
    assert links_idx == [0, 1, 2]
    assert torch.allclose(mass, torch.tensor([[20.0, 4.0, 6.0]] * env.num_envs))
