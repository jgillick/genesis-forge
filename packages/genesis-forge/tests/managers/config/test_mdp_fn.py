"""Lifecycle and rebuild semantics for the MdpFn dataclass base.

The failure modes covered here are all silent at runtime: a rebuild firing during
construction (before the environment is attached), a build() that recurses into
itself, and a rebuild firing on every step because a function stashes per-step
state on ``self``. Build counts are asserted exactly, never "at least once".
"""

import dataclasses
from dataclasses import dataclass, field

import pytest
import torch

from genesis_forge.managers.config import EventMdpFn, MdpFn, ResetMdpFn
from genesis_forge.managers.config.config_item import ConfigItem


@dataclass(kw_only=True, eq=False)
class Counting(MdpFn):
    """Records every build so the tests can assert exact counts."""

    threshold: float = 1.0
    scale: float = 2.0
    label: str = "a"

    def build(self):
        self.builds = getattr(self, "builds", 0) + 1
        self.seen = (self.threshold, self.scale, self.label)
        self._derived = self.threshold * self.scale

    def __call__(self, env):
        return self._derived


"""
Construction
"""


def test_fields_are_keyword_only():
    with pytest.raises(TypeError):
        Counting(1.0)


def test_unknown_field_rejected():
    with pytest.raises(TypeError):
        Counting(nonexistent=1.0)


def test_construction_does_not_build():
    fn = Counting(threshold=3.0)
    assert getattr(fn, "builds", 0) == 0


def test_assignment_before_context_does_not_build():
    fn = Counting()
    fn.threshold = 9.0
    assert getattr(fn, "builds", 0) == 0
    assert fn.threshold == 9.0


def test_env_access_before_context_raises():
    fn = Counting()
    with pytest.raises(RuntimeError, match="not bound"):
        fn.env  # noqa: B018


"""
context() and safe_build() -- the two steps the manager drives separately
"""


def test_context_alone_does_not_build(env):
    fn = Counting(threshold=3.0)
    fn.context(env)
    assert getattr(fn, "builds", 0) == 0
    assert fn.env is env


def test_safe_build_after_context_builds_once(env):
    """build() assigns self.builds, self.seen and self._derived every time; if any
    of those re-entered the hook this would already have blown the stack."""
    fn = Counting(threshold=3.0)
    fn.context(env)
    fn.safe_build()
    assert fn.builds == 1
    assert fn(env) == 6.0


def test_context_rejects_unexpected_kwarg(env):
    fn = Counting()
    with pytest.raises(TypeError):
        fn.context(env, entity=object())


def test_build_can_read_env(env):
    @dataclass(kw_only=True, eq=False)
    class Buffered(MdpFn):
        width: int = 2

        def build(self):
            self.buf = torch.zeros((self.env.num_envs, self.width))

        def __call__(self, env):
            return self.buf

    fn = Buffered()
    fn.context(env)
    fn.safe_build()
    assert fn.buf.shape == (env.num_envs, 2)


"""
Rebuild on param change
"""


def test_field_assignment_rebuilds_once_with_new_value(env):
    fn = Counting(threshold=3.0)
    fn.context(env)
    fn.safe_build()
    fn.threshold = 5.0
    assert fn.builds == 2
    assert fn.seen == (5.0, 2.0, "a")
    assert fn(env) == 10.0


@pytest.mark.parametrize("name", ["_scratch", "scratch"])
def test_non_field_assignment_never_rebuilds(env, name):
    """The guard must key on declared fields, not on an underscore convention."""
    fn = Counting()
    fn.context(env)
    fn.safe_build()
    setattr(fn, name, torch.zeros(3))
    assert fn.builds == 1


def test_build_assigning_a_declared_field_does_not_recurse(env):
    @dataclass(kw_only=True, eq=False)
    class Normalizing(MdpFn):
        angle: float = 0.0

        def build(self):
            self.builds = getattr(self, "builds", 0) + 1
            self.angle = self.angle % 360

        def __call__(self, env):
            return self.angle

    fn = Normalizing(angle=400.0)
    fn.context(env)
    fn.safe_build()
    assert fn.builds == 1
    assert fn.angle == 40.0

    fn.angle = 725.0
    assert fn.builds == 2
    assert fn.angle == 5.0


def test_rebuild_preserves_instance_identity_and_untouched_buffers(env):
    @dataclass(kw_only=True, eq=False)
    class History(MdpFn):
        gain: float = 1.0

        def build(self):
            # Only allocate once — a param change must not wipe history.
            if not hasattr(self, "history"):
                self.history = torch.zeros(self.env.num_envs)
            self.doubled = self.gain * 2

        def __call__(self, env):
            return self.history * self.doubled

    fn = History()
    fn.context(env)
    fn.safe_build()
    before = fn.history
    fn.history[:] = 7.0

    fn.gain = 3.0

    assert fn.history is before
    assert torch.equal(fn.history, torch.full((env.num_envs,), 7.0))
    assert fn.doubled == 6.0


"""
Batched updates
"""


def test_update_rebuilds_once_for_multiple_fields(env):
    fn = Counting(threshold=1.0, scale=1.0, label="a")
    fn.context(env)
    fn.safe_build()
    fn.update(threshold=4.0, scale=5.0, label="z")
    assert fn.builds == 2
    # All three values are visible within that single build — never a partial set.
    assert fn.seen == (4.0, 5.0, "z")


def test_update_before_first_build_sets_without_building():
    fn = Counting()
    fn.update(threshold=8.0)
    assert getattr(fn, "builds", 0) == 0
    assert fn.threshold == 8.0


def test_update_rejects_unknown_field(env):
    fn = Counting()
    fn.context(env)
    fn.safe_build()
    with pytest.raises(AttributeError, match="nonexistent"):
        fn.update(nonexistent=1.0)
    assert fn.builds == 1


def test_update_with_no_arguments_does_not_rebuild(env):
    fn = Counting()
    fn.context(env)
    fn.safe_build()
    fn.update()
    assert fn.builds == 1


"""
Reset
"""


def test_reset_defaults_to_noop(env):
    fn = Counting()
    fn.context(env)
    fn.safe_build()
    fn.reset(torch.tensor([0, 1]))


def test_reset_receives_indices(env):
    @dataclass(kw_only=True, eq=False)
    class Resettable(MdpFn):
        def build(self):
            self.buf = torch.ones(self.env.num_envs)

        def reset(self, envs_idx):
            self.buf[envs_idx] = 0.0

        def __call__(self, env):
            return self.buf

    fn = Resettable()
    fn.context(env)
    fn.safe_build()
    fn.reset(torch.tensor([0, 2]))
    assert torch.equal(fn.buf, torch.tensor([0.0, 1.0, 0.0, 1.0]))


"""
Defaults and identity
"""


def test_default_build_and_call_are_safe_to_inherit(env):
    @dataclass(kw_only=True, eq=False)
    class Stateless(MdpFn):
        weight: float = 1.0

    fn = Stateless()
    fn.context(env)
    fn.safe_build()  # inherited no-op build must not raise
    with pytest.raises(NotImplementedError):
        fn(env)


def test_init_subclass_is_a_backstop_for_a_forgotten_decorator():
    """Always write @dataclass(kw_only=True, eq=False) yourself. griffe (which builds
    the published API reference) only recognizes the literal decorator token in source,
    so an undecorated class renders an empty constructor signature there even though it
    still behaves correctly at runtime -- fields are registered, kw_only is enforced,
    and eq=False still applies, all via __init_subclass__.
    """

    class Forgotten(MdpFn):
        threshold: float = 1.0

    assert [f.name for f in dataclasses.fields(Forgotten)] == ["threshold"]
    assert Forgotten(threshold=5.0).threshold == 5.0
    with pytest.raises(TypeError):
        Forgotten(5.0)  # kw_only still enforced

    a, b = Forgotten(threshold=1.0), Forgotten(threshold=1.0)
    assert a != b and len({a, b}) == 2  # eq=False still enforced


"""
The entity an event function acts on, declared as an ordinary param
"""


def test_an_event_fn_reads_its_entity_param_in_build(env):
    entity = object()

    @dataclass(kw_only=True, eq=False)
    class Placer(EventMdpFn):
        entity: object = None
        height: float = 0.5

        def build(self):
            self.builds = getattr(self, "builds", 0) + 1
            self.target = self.resolve_entity(self.entity)

        def __call__(self, env, envs_idx):
            return self.height

    fn = Placer(entity=entity)
    fn.context(env)
    assert getattr(fn, "builds", 0) == 0  # context() alone still does not build
    fn.safe_build()
    assert fn.target is entity  # build() reads the param, not an injected attribute
    assert fn.builds == 1


def test_an_event_fn_rebuilds_when_its_entity_changes(env):
    """The entity is a declared param, so swapping it rebuilds like any other."""

    @dataclass(kw_only=True, eq=False)
    class Placer(EventMdpFn):
        entity: object = None
        height: float = 0.5

        def build(self):
            self.builds = getattr(self, "builds", 0) + 1
            self.target = self.resolve_entity(self.entity)

        def __call__(self, env, envs_idx):
            return self.height

    fn = Placer(entity=object())
    fn.context(env)
    fn.safe_build()

    fn.height = 1.5
    assert fn.builds == 2

    replacement = object()
    fn.entity = replacement
    assert fn.builds == 3
    assert fn.target is replacement


def test_resolve_entity_falls_back_to_the_environments_robot(env):
    """The fallback the released functions were built on."""
    robot = object()
    env.robot = robot

    @dataclass(kw_only=True, eq=False)
    class Placer(EventMdpFn):
        entity: object = None

        def __call__(self, env, envs_idx):
            return None

    fn = Placer()
    fn.context(env)
    assert fn.resolve_entity(fn.entity) is robot


def test_resolve_entity_raises_when_no_entity_was_given(env):
    @dataclass(kw_only=True, eq=False)
    class Placer(EventMdpFn):
        entity: object = None

        def __call__(self, env, envs_idx):
            return None

    fn = Placer()
    fn.context(env)
    with pytest.raises(RuntimeError, match="no entity"):
        fn.resolve_entity(fn.entity)


def test_resolve_entity_before_context_raises():
    @dataclass(kw_only=True, eq=False)
    class Placer(EventMdpFn):
        entity: object = None

        def __call__(self, env, envs_idx):
            return None

    with pytest.raises(RuntimeError, match="not bound"):
        Placer().resolve_entity(None)


def test_subclassing_the_deprecated_reset_mdp_fn_warns():
    with pytest.warns(DeprecationWarning, match="ResetMdpFn"):

        @dataclass(kw_only=True, eq=False)
        class Placer(ResetMdpFn):
            def __call__(self, env, envs_idx):
                return None

    # It is otherwise an ordinary event function
    assert issubclass(Placer, EventMdpFn)


def test_the_deprecated_reset_mdp_fn_still_gets_the_old_three_arg_call(env):
    """The old signature keeps working, so a deprecation is not a breakage."""
    seen = []

    with pytest.warns(DeprecationWarning):

        @dataclass(kw_only=True, eq=False)
        class Placer(ResetMdpFn):
            def __call__(self, env, entity, envs_idx):
                seen.append((entity, list(envs_idx)))

    entity = object()
    fn = Placer(entity=entity)
    fn.context(env)
    fn.safe_build()

    fn(env, [0, 2])

    assert seen == [(entity, [0, 2])]


def test_a_legacy_subclass_can_chain_up_with_super(env):
    """A legacy subclass of a legacy subclass calls super().__call__(env, entity,
    envs_idx). The shim rebinds __call__ on both, so it has to accept the three-argument
    form as well as the two the manager uses."""
    seen = []

    with pytest.warns(DeprecationWarning):

        @dataclass(kw_only=True, eq=False)
        class Base(ResetMdpFn):
            def __call__(self, env, entity, envs_idx):
                seen.append(("base", entity, list(envs_idx)))

    with pytest.warns(DeprecationWarning):

        @dataclass(kw_only=True, eq=False)
        class Child(Base):
            def __call__(self, env, entity, envs_idx):
                seen.append(("child", entity, list(envs_idx)))
                super().__call__(env, entity, envs_idx)

    entity = object()
    fn = Child(entity=entity)
    fn.context(env)
    fn.safe_build()

    fn(env, [1])

    assert seen == [("child", entity, [1]), ("base", entity, [1])]


def test_a_legacy_call_taking_var_args_is_left_alone(env):
    """Guessing at a *args signature would be worse than not adapting it, so the shim
    declines and the function keeps whatever signature it was written with."""
    with pytest.warns(DeprecationWarning):

        @dataclass(kw_only=True, eq=False)
        class Loose(ResetMdpFn):
            def __call__(self, env, *args):
                return args

    fn = Loose(entity=object())
    fn.context(env)
    fn.safe_build()

    # Unadapted: it receives exactly what the manager passes, with no entity spliced in
    assert fn(env, [0]) == ([0],)


def test_a_four_arg_call_whose_third_param_is_not_entity_is_left_alone(env):
    """Four parameters alone does not make it the legacy signature."""
    with pytest.warns(DeprecationWarning):

        @dataclass(kw_only=True, eq=False)
        class NotLegacy(ResetMdpFn):
            def __call__(self, env, envs_idx, scale):
                return (list(envs_idx), scale)

    fn = NotLegacy(entity=object())
    fn.context(env)
    fn.safe_build()

    assert fn(env, [3], 2.0) == ([3], 2.0)


def test_the_deprecated_reset_mdp_fn_resolves_entity_before_build(env):
    """Subclasses read self.entity in build(), which used to come from the manager."""
    built_with = []

    with pytest.warns(DeprecationWarning):

        @dataclass(kw_only=True, eq=False)
        class Placer(ResetMdpFn):
            def build(self):
                built_with.append(self.entity)

            def __call__(self, env, entity, envs_idx):
                return None

    robot = object()
    env.robot = robot
    fn = Placer()  # no entity passed: falls back to env.robot
    fn.context(env)
    fn.safe_build()

    assert built_with == [robot]
    assert fn.entity is robot


def test_the_deprecated_reset_mdp_fn_runs_through_a_config_item(env):
    """
    The way every manager actually reaches a reset function: ConfigItem.execute passes
    ``envs_idx`` by KEYWORD. A shim that only took positional args raised TypeError on
    the first reset, which calling it positionally never caught.
    """
    seen = []

    with pytest.warns(DeprecationWarning):

        @dataclass(kw_only=True, eq=False)
        class Placer(ResetMdpFn):
            def __call__(self, env, entity, envs_idx):
                seen.append((entity, list(envs_idx)))

    robot = object()
    env.robot = robot
    item = ConfigItem({"fn": Placer()}, env)
    item.build()

    item.execute(envs_idx=[0, 2])

    assert seen == [(robot, [0, 2])]


def test_the_deprecated_reset_mdp_fn_rejects_an_unknown_keyword(env):
    """The shim takes **kwargs, so it has to reject a typo rather than swallow it."""
    with pytest.warns(DeprecationWarning):

        @dataclass(kw_only=True, eq=False)
        class Placer(ResetMdpFn):
            def __call__(self, env, entity, envs_idx):
                pass

    fn = Placer(entity=object())
    fn.context(env)
    fn.safe_build()

    with pytest.raises(TypeError, match="unexpected keyword argument 'env_ids'"):
        fn(env, env_ids=[1])


def test_the_deprecated_reset_mdp_fn_leaves_a_two_arg_call_alone(env):
    seen = []

    with pytest.warns(DeprecationWarning):

        @dataclass(kw_only=True, eq=False)
        class Placer(ResetMdpFn):
            def __call__(self, env, envs_idx):
                seen.append(list(envs_idx))

    fn = Placer(entity=object())
    fn.context(env)
    fn.safe_build()

    fn(env, [1])

    assert seen == [[1]]


"""
default_factory params
"""


@dataclass(kw_only=True, eq=False)
class DecoratedFactory(MdpFn):
    items: list = field(default_factory=lambda: [1])
    size: int = field(default=2, metadata={"unit": "m"})


class UndecoratedFactory(MdpFn):
    items: list = field(default_factory=lambda: [1])
    size: int = field(default=2, metadata={"unit": "m"})


factory_parents = pytest.mark.parametrize(
    "parent", [DecoratedFactory, UndecoratedFactory]
)


def make_subclasses(parent):
    @dataclass(kw_only=True, eq=False)
    class Decorated(parent):
        extra: float = 1.0

    class Undecorated(parent):
        extra: float = 1.0

    @dataclass(kw_only=True, eq=False)
    class Grandchild(Decorated):
        more: list = field(default_factory=list)

    return [parent, Decorated, Undecorated, Grandchild]


@factory_parents
def test_default_factory_is_inherited(parent):
    for cls in make_subclasses(parent):
        fn = cls()
        assert fn.items == [1]
        assert fn.size == 2
        assert cls(items=[3]).items == [3]


@factory_parents
def test_default_factory_makes_a_separate_value_for_each_instance(parent):
    for cls in make_subclasses(parent):
        assert cls().items is not cls().items


@factory_parents
def test_field_metadata_is_inherited(parent):
    for cls in make_subclasses(parent)[1:]:
        fields = {f.name: f for f in dataclasses.fields(cls)}
        assert fields["size"].metadata == {"unit": "m"}


@factory_parents
def test_a_subclass_can_replace_a_default_factory(parent):
    @dataclass(kw_only=True, eq=False)
    class NewDefault(parent):
        items: list = field(default_factory=lambda: [9])

    @dataclass(kw_only=True, eq=False)
    class NoDefault(parent):
        items: list

    assert NewDefault().items == [9]
    assert NoDefault(items=[4]).items == [4]
    with pytest.raises(TypeError):
        NoDefault()
    # The parent isn't changed
    assert parent().items == [1]


def test_default_factory_is_inherited_with_multiple_parents():
    class Mixin(MdpFn):
        names: list = field(default_factory=list)

    @dataclass(kw_only=True, eq=False)
    class Both(Mixin, DecoratedFactory):
        pass

    assert Both().items == [1]
    assert Both().names == []


def test_a_legacy_subclass_reads_the_entity_off_underscore_entity(env):
    """The deprecated base resolved the entity onto `_entity`, so a legacy subclass
    that reads it there keeps working."""
    seen = []

    with pytest.warns(DeprecationWarning):

        @dataclass(kw_only=True, eq=False)
        class Placer(ResetMdpFn):
            def __call__(self, env, entity, envs_idx):
                seen.append(self._entity)

    entity = object()
    fn = Placer(entity=entity)
    fn.context(env)
    fn.safe_build()

    fn(env, [0])

    assert seen == [entity]
