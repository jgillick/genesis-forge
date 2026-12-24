# Curriculum

Curriculum functions, for the [CurriculumManager](../managers/curriculum.md): the functions
it executes as training progresses, and the conditions that decide when. See the
[Curriculum guide](../../guide/curriculum.md) for examples.

::: genesis_forge.mdp.curriculum
    options:
      members: false

::: genesis_forge.mdp.curriculum.value
    options:
      inherited_members: false
      show_if_no_docstring: false
      filters:
        - "!^_"
        - "!^(build|reset|logging_values)$"

::: genesis_forge.mdp.curriculum.terrain
    options:
      inherited_members: false
      show_if_no_docstring: false
      filters:
        - "!^_"
        - "!^(build|reset|logging_values)$"

::: genesis_forge.mdp.curriculum.conditions
    options:
      inherited_members: false
      show_if_no_docstring: false
      filters:
        - "!^_"
        - "!^(build|reset|logging_values)$"
