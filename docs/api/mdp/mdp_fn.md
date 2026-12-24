# MdpFn Base Classes

The base classes for writing your own MDP functions with params. Declare the params as dataclass fields, and put the logic in `__call__`:

```python
@dataclass(kw_only=True, eq=False)
class my_reward(MdpFn):
    target_height: float = 0.3

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        return torch.square(env.robot.get_pos()[:, 2] - self.target_height)
```

| Base class           | Use it for                                               |
| -------------------- | -------------------------------------------------------- |
| `MdpFn`              | Rewards, terminations and observations                   |
| `ResetMdpFn`         | Deprecated: use `EventMdpFn` with an `entity` param      |
| `EventMdpFn`         | Events that happen all at once                           |
| `DurationEventMdpFn` | Events that last, with `start`, `step` and `end` methods |
| `CurriculumMdpFn`    | Curriculum changes made for all environments at once     |
| `PerEnvCurriculumMdpFn` | Curriculum changes made for each environment as its episode ends |

The two event classes are documented with the [EventManager](../managers/event.md), and the two curriculum classes with the [CurriculumManager](../managers/curriculum.md).

::: genesis_forge.managers.MdpFn

::: genesis_forge.managers.ResetMdpFn
