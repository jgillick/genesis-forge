# Randomizers

Domain randomization functions, for the [EventManager](../managers/event.md). Each one
samples per environment, so each of your parallel environments trains a slightly
different robot and the policy learns to work across a range, not one exact model.

Add them to `on_startup` or `on_reset` on the EventManager. A randomizer in
`on_startup` draws uniformly from the range once per environment, and those values stay
for the whole run. `on_reset` draws again every episode, which costs training
throughput, though each draw starts from the robot's original value, so it never
compounds.

::: genesis_forge.mdp.randomize
    options:
      inherited_members: false
      show_if_no_docstring: false
      filters:
        - "!^_"
        - "!^(build|reset|start|step|end|debug_draw)$"
