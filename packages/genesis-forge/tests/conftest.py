"""Shared fixtures for the Genesis Forge test suite.

These tests exercise pure-Python framework behavior (config item dispatch, MDP
function lifecycle) and never build a Genesis scene, so the environment is faked.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace

import genesis as gs
import numpy as np
import pytest
import torch


@dataclass
class FakeEnv:
    """Stands in for a GenesisEnv wherever only the plain attributes are read."""

    num_envs: int = 4
    num_actions: int = 0
    dt: float = 0.02
    step_count: int = 0
    actions: object = None
    extras: dict = field(default_factory=lambda: {"episode": {}})
    extras_logging_key: str = "episode"
    episode_length: object = None
    max_episode_length: object = None
    reset_envs_mask: torch.Tensor = None

    def __post_init__(self):
        if self.reset_envs_mask is None:
            self.reset_envs_mask = torch.zeros(self.num_envs, dtype=torch.bool)

    @property
    def all_envs_idx(self) -> torch.Tensor:
        return torch.arange(self.num_envs, dtype=torch.long)


@pytest.fixture
def env() -> FakeEnv:
    return FakeEnv()


@pytest.fixture(autouse=True)
def _fake_genesis_globals(monkeypatch):
    """
    Some functions read `gs.device`/`gs.tc_float`/`gs.tc_int`/`gs.tc_bool` to place or
    type torch buffers. These are only set by a real `gs.init()` -- stub them directly
    instead, which is lighter than `gs.init()` and sufficient since nothing here
    depends on the rest of what init() sets up. `gs.device` is a real `torch.device`
    (not a plain string) since some code reads its `.type` attribute.
    """
    monkeypatch.setattr(gs, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)
    monkeypatch.setattr(gs, "tc_int", torch.int32, raising=False)
    monkeypatch.setattr(gs, "tc_bool", torch.bool, raising=False)
    # Read by the Genesis terrain generators the TerrainLayout subterrains call
    monkeypatch.setattr(gs, "np_float", np.float32, raising=False)
    # The float32 epsilon `gs.init()` would set; read by genesis.utils.geom functions
    monkeypatch.setattr(gs, "EPS", float(np.finfo(np.float32).eps), raising=False)


class FakeDebugScene:
    """
    Stands in for a built Genesis >= 1.5 scene's debug drawing. Like Genesis, it keeps one pose
    per environment for each debug mesh, and `update_debug_objects` replaces them.
    """

    def __init__(self, num_envs: int, rendered_envs_idx: list[int] | None = None):
        self.is_built = True
        self.num_envs = num_envs
        self.vis_options = SimpleNamespace(rendered_envs_idx=rendered_envs_idx)
        self.rendered = (
            rendered_envs_idx
            if rendered_envs_idx is not None
            else list(range(num_envs))
        )
        self.meshes: list[SimpleNamespace] = []

    def _per_env_poses(self, poses) -> torch.Tensor:
        """One pose per environment, from one per rendered environment"""
        poses = torch.as_tensor(poses, dtype=torch.float32)
        assert poses.shape == (len(self.rendered), 4, 4)
        assert poses.isfinite().all(), (
            "Genesis can't decompose a pose that isn't finite"
        )
        per_env = poses[:1].repeat(self.num_envs, 1, 1)
        per_env[self.rendered] = poses
        return per_env

    def draw_debug_mesh(self, mesh, T):
        drawn = SimpleNamespace(mesh=mesh, poses=self._per_env_poses(T))
        self.meshes.append(drawn)
        return drawn

    def update_debug_objects(self, objs, poses):
        for drawn, pose in zip(objs, poses, strict=True):
            drawn.poses = self._per_env_poses(pose)

    def shown(self, drawn: SimpleNamespace) -> list[int]:
        """The rendered environments that show a debug mesh, which isn't scaled to nothing"""
        return [i for i in self.rendered if drawn.poses[i, :3, :3].abs().sum() > 0]

    def arrow_vec(self, arrow) -> torch.Tensor:
        """The vector of an ArrowMarker in each environment, from its shaft and head"""
        shaft, head = arrow._shaft._debug_object.poses, arrow._head._debug_object.poses
        head_z = head[:, :3, 2]
        head_length = torch.linalg.norm(head_z, dim=-1, keepdim=True) * (
            arrow.radius * arrow.HEAD_LENGTH_RATIO
        )
        direction = head_z / torch.linalg.norm(head_z, dim=-1, keepdim=True)
        return shaft[:, :3, 2] + direction * head_length


class FakeLegacyDebugScene:
    """Stands in for a built Genesis < 1.5 scene, which draws each debug mesh once, in world coordinates."""

    def __init__(self, num_envs: int):
        self.is_built = True
        self.vis_options = SimpleNamespace(rendered_envs_idx=None)
        self.envs_offset = np.zeros((num_envs, 3))
        self.envs_offset[:, 0] = np.arange(num_envs) * 10.0
        self.nodes: dict[int, np.ndarray] = {}
        self._count = 0

    def draw_debug_mesh(self, mesh, T):
        self._count += 1
        self.nodes[self._count] = T
        return self._count

    def clear_debug_object(self, node):
        del self.nodes[node]


@pytest.fixture
def debug_scene(env, monkeypatch) -> FakeDebugScene:
    """A fake Genesis >= 1.5 scene, set on the fake env, that records the debug meshes"""
    monkeypatch.setattr("genesis_forge.debug.legacy.GENESIS_BEFORE_1_5", False)
    env.scene = FakeDebugScene(env.num_envs)
    return env.scene


@pytest.fixture
def legacy_debug_scene(env, monkeypatch) -> FakeLegacyDebugScene:
    """A fake Genesis < 1.5 scene, set on the fake env, that records the debug meshes"""
    monkeypatch.setattr("genesis_forge.debug.legacy.GENESIS_BEFORE_1_5", True)
    env.scene = FakeLegacyDebugScene(env.num_envs)
    return env.scene


class _BareScene:
    """A Genesis scene with nothing in it, for a ManagedEnvironment whose managers need no physics."""

    def build(self, n_envs):
        pass

    def step(self):
        pass


@pytest.fixture
def make_managed_env():
    """
    Make a real ManagedEnvironment over an empty scene, with the managers that
    ``configure(env)`` creates, so tests can step and reset it like a training loop.
    Its episodes never time out on their own.
    """
    from genesis_forge import ManagedEnvironment

    class _Env(ManagedEnvironment):
        def __init__(self, configure, num_envs):
            self._configure = configure
            super().__init__(num_envs=num_envs, dt=0.02, max_episode_length_sec=None)
            self.scene = _BareScene()

        def config(self):
            self._configure(self)

    def make(configure, num_envs: int = 4):
        env = _Env(configure, num_envs)
        env.build()
        env.reset()
        return env

    return make
