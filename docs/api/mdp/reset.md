# Resets

Simple functions that set an entity's state at the start of each episode, for the
[EventManager](../managers/event.md)'s `on_reset` configuration.

::: genesis_forge.mdp.reset
    options:
      inherited_members: false
      show_if_no_docstring: false
      filters:
        - "!^_"
        - "!^(build|reset|start|step|end|debug_draw)$"
        - "!^(XYZRotation|XYZOffset)$"
        - "!^randomize_link_mass_shift$"
