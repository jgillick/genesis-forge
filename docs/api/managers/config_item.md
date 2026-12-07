# Config Items

Each entry in a manager's `cfg` dict becomes a config item. You'll use these when you change a reward or termination during training, such as in a curriculum:

```python
self.reward_manager.cfg["height"].weight = -25.0
self.reward_manager.cfg["height"].increment_param("target_height", 0.01, limit=0.4)
```

::: genesis_forge.managers.config.ConfigItem

::: genesis_forge.managers.config.RewardConfigItem

::: genesis_forge.managers.config.TerminationConfigItem

::: genesis_forge.managers.config.ObservationConfigItem
