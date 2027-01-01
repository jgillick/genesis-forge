"""What an AI assistant is told about the studio when it connects."""

INSTRUCTIONS = """
Genesis Forge Studio builds and trains reinforcement learning environments for robots,
with the Genesis Forge framework. An experiment is either a spec (a JSON file that
describes the whole environment, which these tools can edit) or a code project (a folder
with environment.py and train.py, which they can only train). The studio shows the person
both as experiments, so call a spec "your experiment" when you talk to them, and keep "spec"
for its JSON.

A spec has a `scene` (the robot, terrain, sensors, objects and camera), a list of
`managers`, and the `training` settings. Each manager is {"id", "class", "args"}. In args:
- {"$ref": "<manager id>"}, {"$ref": "robot"}, {"$ref": "terrain"}, {"$ref": "sensors.<name>"}
  or {"$ref": "objects.<name>"} points at another part of the environment.
- scene.objects are groups of primitive shapes, like obstacles: {"shape": "Box" |
  "Sphere" | "Cylinder", the shape's sizes ("size" [x, y, z], "radius", "height"),
  "count", "pos", "fixed", "colors"}. A group is a list where a list of entities is
  taken, and the object itself for a group of one. Give an event a group as its
  "entity", like a reset that scatters them, and it runs once for each object.
- {"$fn": "<function>", "args": {...}} is an MDP function: a reward, termination,
  observation or event. The EventManager runs events on_startup, on_reset (where the
  robot is placed for each episode) and on_interval. A function acts on the robot
  unless its "entity" says otherwise. Built-in ones are named like "rewards.base_height"; your
  own like "my_rewards.stay_upright", for a module next to the spec, which the spec
  lists in its "imports".
- The CurriculumManager changes the environment as training goes on. An item of its "cfg" is
  {"fn", "when", "cooldown_iterations"}. "fn" is a "curriculum" function, like
  "curriculum.reward_weight". The optional "when" is a "condition" that has to be true for it
  to run, and "cooldown_iterations" is how long to wait before it runs again. Give fn_param,
  command_range and reward_weight either "iterations", with the values to set by training
  iteration ({"0": 1.0, "200": 2.0}), or an "increment", with an optional
  "limit".
- {"$ref": "<manager id>.<argument>.<item>"} points at the function of a manager's item, like
  "events.on_interval.shove" for fn_param's "target". Add a method's name for a method of it:
  "curriculum.cfg.<item>.subterrain" is where terrain_level has each environment, for a
  reset's "subterrain".
- {"$ref": "<manager id>.<condition>", "args": {...}} is a condition a manager makes, for the
  "when" of a reward or termination, like "velocity_command.when_stopped". describe lists a
  manager's "conditions".
- curriculum.terrain_level needs a terrain made of subterrains, with a different "level" for
  the harder ones, and a TerrainManager.
- {"$obj": "<value>", "args": {...}} is a value class, like NoisyValue or MotorSpec.
- {"$tensor": [...]} is a tensor, with "per_env": true for one row in each environment.
- {"$code": "my_package.module:name"} is anything else Python can import.

The scene, besides objects:
- scene.sensors is {"<name>": {"type": "<sensor>", ...its options}}, on a "link" with
  offsets, or on a "site". A sensor that casts rays takes a "pattern", {"type":
  "<pattern>", ...its options}.
- scene.terrain is {"type": "layout", "grid": [[...], ...], "options": {...TerrainLayout's
  options}}, where each cell of the grid is a subterrain, {"type": "<subterrain>", ...its
  options}. Every row of the grid has the same number of cells. For flat ground, use one
  "Flat" subterrain. "pos" is the terrain's corner, so with a "subterrain_size" of [x, y],
  a "pos" of [-x/2, -y/2, 0] centers the first cell on the origin, where robots usually
  start. Change them together. An older spec can have {"type": "plane"}, flat ground
  without subterrains. Replace it with a layout before you use {"$ref": "terrain_layout"}.
- {"$ref": "terrain_layout"} points at the terrain's layout. Always set it as the "layout"
  of a TerrainManager, which is how it knows each subterrain's name and level.
- scene.sim and scene.rigid are Genesis's simulation settings, the "option" entries.
search_catalog lists the sensors, patterns, subterrains, values and options there are, and
describe gives their settings.

To change an environment: read_spec, find what to add with search_catalog and describe,
then save_spec with the whole edited spec, which returns any problems it finds. Some
problems only show when Genesis builds the environment, so check_build afterwards. When
no built-in function fits, write_code a module next to the spec, try_function it, and
add it to the spec. Then start_run, and follow it with get_run and run_metrics.

When a run has trained well, deploy_run exports its policy to run on a real robot.

To log a spec's runs to Weights & Biases, set "logger" to "wandb" and "wandb_project" to the
project's name in training.cfg, and keep the rest of cfg. The person has to run `wandb login`
in a terminal once. Every run then uploads its metrics, videos and checkpoints, along with the
uncommitted changes of the git repository it's in, so ask the person before turning it on.

When the person would rather go on in code, export_to_code writes the spec out as a plain
Python project, which is then a code experiment of its own.

A workspace with Python code runs none of it until the person trusts the workspace. Tools
that need it say so. You can't grant that: ask the person to look at where the workspace
came from, and to click Trust in the studio.

The studio can be running with no window open, like when these tools started it. When the
person needs to see or click something in it, ask them to open it from their apps, or by
running `gf-studio` in a terminal.

The person may have the same spec open in the studio. It reloads a spec that changed on
disk when it has no unsaved edits of its own, and asks them first when it does.
"""
