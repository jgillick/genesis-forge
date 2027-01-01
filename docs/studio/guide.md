# Studio Guide

This page covers everything Genesis Forge Studio can do, from installing it to deploying a trained policy. If you're new to the studio, start with the [overview](index.md), or train [your first robot](first_robot.md).

## Install and start

On a Mac with Apple silicon, or on Linux:

```bash
curl -LsSf https://docs.genesisforge.io/en/latest/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://docs.genesisforge.io/en/latest/install.ps1 | iex
```

This adds the studio to your apps, and you can also start it with `gf-studio`.

!!! warning "Windows"

    We haven't tested training on a GPU in Windows yet.

??? note "Install with pip instead"

    Install the studio into your project's environment if your own reward functions use other packages that you've installed there:

    ```bash
    pip install genesis-forge-studio
    gf-studio
    ```

    `gf-studio shortcut` adds it to your apps. On Windows, pip installs a version of PyTorch that only uses the CPU. To train on an NVIDIA GPU, install the CUDA version with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

The studio opens in a window of its own. On Linux, that takes Chrome, Edge, Brave or Chromium, and without one of them it opens in a browser tab.

The first time, it asks you to pick a workspace, which is the folder that holds your robot experiments. After that, it opens the workspace and experiment you used last. To change workspaces, open the menu at the top left and click **Switch…**, where the workspaces you've opened before are listed too.

!!! warning "Workspaces from someone else"

    A workspace can include Python code, like custom reward functions, which runs when you open, check or train an experiment. The studio won't run any of it until you say that you trust the workspace.

    If the workspace came from someone else, read through its `.py` files and the JSON files in `specs/` before you click **Trust**.

## Experiments

An experiment is one environment you train. Pick one from the menu at the top left. The studio finds two kinds in your workspace:

- **Built in the studio:** the ones you make and edit here. Each is a JSON file called a [spec](#the-spec-file), which is a `spec.json`, or any JSON file in a `specs/` folder.
- **From your code:** a folder with an `environment.py` and a `train.py`, like the examples. The studio can train and watch these, but you edit them in your own editor.

The studio looks up to three folders deep in the workspace.

To start a new one, choose **+ New experiment** from the same menu. It's saved in the workspace's `specs/` folder. **Start from** sets what's in it:

- **Go2 Walking:** a finished environment that's ready to train. Start here if you're new to this.
- **Blank template:** a Go2 on flat ground, with no actions, observations or rewards. You'll need to add all three before it can learn anything.
- **Unitree Humanoid Walk:** the Unitree G1, a humanoid robot, learning to walk.
- **Puck:** a robot that learns to balance on two wheels, on flat and wavy ground.
- **Another example:** if you run the studio from a clone of the Genesis Forge repo, it also lists the [wheeled robot navigation](../guide/examples.md) example.
- **Copy one of yours:** a copy of an experiment you already have.

The list has a search field, so you can type part of a name to find one.

### Rename, duplicate or delete an experiment

To change an experiment's name, choose **More**, then **Rename**, and save. Its file keeps the same name, so its past runs stay with it.

To try a change without losing what you have, choose **More**, then **Duplicate**. The copy opens with a name you choose, and has no runs yet. If you have unsaved changes, they're saved to the original first, so both have them.

To delete it, choose **More**, then **Delete**. It goes to your computer's trash. If the experiment is training, stop the run first.

Its past runs are kept, but the studio doesn't show them without the experiment. To delete their policies, videos and logs too, check **Also delete its past runs**. Your robot files and Python code are always kept, since other experiments can use them.

To delete a code experiment, delete its folder yourself.

### Train your own code

The studio trains a code experiment with [uv](https://docs.astral.sh/uv/), in the project's own environment. It passes your `train.py` these options, so the script has to accept them: `--num_envs`, `--max_iterations`, `--device` and `--exp_name`. If your script uses [`train_parser()`](../guide/training.md#the-training-script), it already does.

The script also has to save its logs to `logs/<exp_name>`, where the studio looks for the charts, videos and checkpoints. Every run gets its own name, like `studio-20261205-202925-9022`, so a new run never replaces an older one.

## Build an environment

The **Build** view has the parts of your environment down the left. Click a part to open it:

| Part         | What's in it                                                                                                                                                    |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Robot        | The robot, and where it starts                                                                                                                                  |
| Actuators    | The [actuators](../guide/managers/actuator.md), and the [actions](../guide/managers/action.md) that control them                                                |
| Sensors      | The sensors on your robot, and the [contacts](../guide/managers/contact.md) to track                                                                            |
| Observations | The [observations](../guide/managers/observation.md) that the policy sees, and the privileged ones that are only used in training                               |
| Commands     | The [commands](../guide/managers/command.md) it's told to follow, like a target velocity                                                                        |
| Rewards      | The [rewards](../guide/managers/reward.md), with a negative weight for anything to discourage                                                                   |
| Terminations | What [ends an episode](../guide/managers/termination.md), like falling over                                                                                     |
| Events       | The [events](../guide/managers/event.md) that happen on startup, on reset, and at intervals                                                                     |
| Curriculum   | What [changes as training goes on](../guide/curriculum.md), usually to make the task harder                                                                     |
| Scene        | The [terrain](../guide/managers/terrain.md) and objects, the camera that records videos, and the simulation settings                                            |
| Training     | The training settings, and [monitors](../guide/managers/monitor.md), which log values like the power your motors draw                                           |

Each row has its name, and what it does. Click it to see its settings. A setting you haven't changed shows its default, and you click it to change it.

Observations, rewards, terminations and events are each held by a manager, which has settings of its own, like how many past steps the policy sees. The manager's name is above its list, and **Settings** next to it opens them.

The parts you set up on the robot itself, like its sensors, open next to it in 3D. Drag the edge between them to give either one more room. There, the settings you haven't changed are behind a link, like **2 more settings, at their defaults**. The other parts use the whole window, with the settings beside the list. To get back to the robot, close the part with **×**, or click it again on the left.

If you know what a setting is called, but not where it is, type its name into **Find any setting** at the top.

In a new experiment, an orange dot marks a part that your robot can't train without. Open the part, and click the dashed box to add what's missing.

Your edits aren't saved until you save them, with **Save** or ⌘S (Ctrl+S on Linux and Windows). Undo and redo are next to it. The status beside them shows any problems the studio finds in the experiment, such as a reward that's missing a required setting.

### Pick a robot

Open **Robot**. You can start from one of the robots in the list, like the Unitree Go2 or ANYmal C, or choose **Browse…** to use your own URDF or MJCF file.

The 3D view shows your robot as Genesis loads it. To see its links and joints, choose **Show** at the bottom right. **X-ray** lets you see through the robot, which helps when you're picking out a link.

To add a sensor, open **Sensors** and choose **Add a sensor**, or click a link and choose **IMU**, **Raycaster** or **Contact**. Then drag it into place, or pick where it goes in **Mounted on**. If your MJCF model marks where a sensor goes with a `<site>`, the site shows as a small purple diamond, and under its link in **Show**. Pick it in **Mounted on**, or click it, to put a sensor exactly there (see [MJCF Sites](../api/other/mjcf.md)).

### Add obstacles

To put obstacles, a goal or anything else in the scene, open **Scene**, choose **Add an object**, and pick a box, sphere or cylinder. Set **Count** for a group of them, and add colors, which the objects take in turn. They start in a row in front of the robot.

To move them around for each episode, add a reset event, like `randomize_annulus_position`, and choose the group as its **Entity**. The event runs once for each object in the group. Wherever a manager takes a list of entities, like the contact manager's `with_entity` or the `keep_clear` reward, the group fits there too.

### Pose it

![Posing the robot's front leg](../media/studio/pose.jpg)

Choose **Pose** at the bottom left of the 3D view, and drag the sliders to move each joint. To make the current custom pose your robot's starting pose, choose **Save to actuator_manager**. That writes it to the [actuator manager's](../guide/managers/actuator.md) `default_pos`, which is where the joints go back to on every reset.

A new pose can leave your robot floating above the ground, or sunk into it. Click **Place on ground**, below the sliders, to set your robot's starting height so that it stands on the ground. The studio does this for you when you pick a new robot.

### Add rewards, observations and terminations

![Searching the built-in rewards](../media/studio/add_reward.jpg)

Open **Rewards**, choose **Add a reward**, and search by name or tag. The tags group the functions by what they're about, like `posture`, `motion` or `contact`, so you can find what's there without knowing the names. Each function shows the first line of its documentation, so you can see what it does before you add it.

To reorder a list, drag the dots beside a row, or press the up and down arrow keys on them. For most lists, the order is only for you to read, but it matters for two of them:

- **Observations.** The policy gets them in this order, so a policy you trained before the change no longer fits the experiment. You can still deploy that policy, since its run keeps its own copy of the experiment.
- **Startup and reset events.** They run in this order, so an event can build on what the one before it did.

Once it's added, its weight and settings open beside the list. A function that penalizes something starts with a weight of -1, so it counts against your robot. Observations, terminations and events work the same way.

### Make it harder as it learns

If your robot can't learn the full task from scratch, a [curriculum](../guide/curriculum.md) starts it on an easy version, and makes it harder as training goes on. Open **Curriculum**, choose **Add a curriculum**, and pick what changes:

- **`reward_weight`:** how much one of your rewards counts.
- **`command_range`:** what your robot is asked to do, like how fast it walks.
- **`fn_param`:** a setting of a reward, event or any other function in your environment. Pick the function as the **Target**, and then the setting as the **Param**.
- **`terrain_level`:** how hard the terrain is under each robot.

The first three can change in two ways. To change at fixed points in training, set **Iterations**, and add a row for each iteration with the value it starts using. To change a little at a time, set **Increment**, and a **Limit** to stop at. Set **When** as well, and it only changes while that's true. For example, `reward_at_least` waits until one of your rewards is high enough.

For `terrain_level`, open **Scene** and click the terrain. Give each subterrain a **Level**, and choose **+ Add a terrain manager**. Then set **Promote** to what your robot has to do to move up a level, like a `reward_at_least`. It's required, or no robot would ever leave the first level. A robot that falls goes back down a level, and you can set **Demote** to move it down for other reasons too.

To start each robot on its own level, add a `subterrain_center` reset event. Set its **Subterrain** to **from a function**, and pick your curriculum step's `subterrain`.

The studio counts the training iterations for you, so there's nothing to set for that.

### Write your own

![Writing a reward in the studio](../media/studio/code_editor.jpg)

When none of the built-in functions fit, search for "write" and choose **Write your own reward…**. The studio opens a Python file next to your experiment's file, `my_rewards.py`, with a new reward ready to fill in:

```python
@dataclass(kw_only=True, eq=False)
class new_reward(MdpFn):
    """
    Reward for keeping the robot's base near a height. This line is the help in the studio.

    The last line tags it, to find it by in the studio.

    Tags: posture
    """

    # Each field is a setting you can change in the studio
    target_height: float = 0.3

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        height = env.robot.get_pos()[:, 2]
        # Zero at the target, more negative the further away it is
        return -torch.square(height - self.target_height)
```

These are ordinary Genesis Forge [MDP functions](../guide/rewards.md), so anything you write here works in a code project too.

**Try it** runs your function once on the robot, posed as it is in the 3D view, and shows what it returned. If it fails, it shows the error and the line it happened on. The first try builds the environment, which takes a few seconds.

**Use new_reward here** adds it to your rewards. From then on, it's in the search like the built-in ones.

### Check the build

Some problems only show up when Genesis builds the environment, like a link name your robot doesn't have. **Check build**, in the **More** menu, builds your environment once, on the CPU, and shows anything that went wrong. It's much quicker than finding out from a failed training run.

### The spec file

The studio saves each experiment you build in a JSON file, called a spec. It's plain text, so you can read it, keep it in git, and see what changed between two versions. To see it in the studio, choose **More**, then **Show the JSON**. Here's part of the reward manager from [examples/basic/spec.json](https://github.com/jgillick/genesis-forge/blob/main/examples/basic/spec.json):

```json
{
  "id": "reward_manager",
  "class": "RewardManager",
  "args": {
    "cfg": {
      "height_target": {
        "weight": -50,
        "fn": { "$fn": "rewards.base_height", "args": { "target_height": 0.3 } }
      }
    }
  }
}
```

[Spec Files](specs.md) explains the format, and how to use a spec in your own Python.

## Train

![Starting a training run](../media/studio/train.jpg)

Choose **Train** at the top right. Set the number of environments, the number of iterations, and whether to train on the GPU or the CPU, then choose **Start run**. The defaults come from the training settings under **Training** in the Build view, where you can also choose how often to record a video.

A run trains the experiment as it's saved, so save your edits first. Runs share one GPU, so the studio runs one at a time and queues the rest.

If the experiment is missing actions, observations or rewards, you can't train yet, and the button shows how many parts are left to fill in.

### Get an alert when a run ends

Training can take hours, so the studio shows a notification when a run finishes or fails, with the error if there is one. Its icon also bounces in the Dock, or flashes in the Windows taskbar. You won't get one for a run you stop yourself, or while you're looking at that experiment's runs.

On a Mac, the first run asks whether the studio may send notifications. On Linux, they need `notify-send`, which most desktops have. To turn alerts off, choose **Train** and clear **Alert me when a run ends**.

The alerts show on the computer that's training, so you won't see them for a studio on a [remote training machine](#use-a-remote-training-machine).

## Watch it learn

![A training run](../media/studio/run.jpg)

The **Runs** view opens on the experiment's newest run. To see an earlier one, open the menu at the top and pick it from the list, which has when each run started, how it ended and how long it took. For the run you pick, it shows:

- **Progress:** the iteration it's on, how long each one takes, and about how long the run has left. **Stop** ends it early, and the checkpoints saved so far are kept.
- **Charts:** the mean reward and episode length, updating as it trains. **Show all metrics** adds a chart for every value training logs, including each of your rewards and terminations on their own.
- **Latest video:** the newest recording, which switches to the next one when it's ready. Earlier videos are in the menu above it.
- **Output:** everything the training script printed.
- **Trained with:** what the run trained, so you can come back to it later. That's the random seed, the git commit and any uncommitted changes, the experiment as it was when the run started, and where its checkpoints and logs are. **View as trained** opens that version of it.

### Resume a run

If a run was stopped, failed or was interrupted (like when your computer restarts), choose **Resume** at the top of its page. It goes on from its latest checkpoint, up to the number of iterations you started it with.

- **Some iterations are trained again.** By default there's a checkpoint every 100 iterations, so a run that stopped at 180 goes on from 100. To lose less, lower `save_interval` in the training settings before you start a run.
- **It keeps the settings it started with.** Changes you've made to the experiment since aren't used. To train those, start a new run.
- **It uses your Python code and robot files as they are now.** The run only keeps a copy of the experiment's settings, so if you've changed your own functions or the robot's model since, the rest of the training uses the new ones.
- **In Weights & Biases,** the rest of the training shows up as a separate run.

A [code experiment](#train-your-own-code) can't be resumed from the studio, since the studio runs your own `train.py`.

### Compare runs

**Open TensorBoard** puts the charts of all your runs on the same axes. To see what you changed between two runs, open **Trained with** on the older one and click **View changes**. It lists what's different in the experiment since that run.

### Play back a policy

The studio shows the videos recorded during training. To watch a trained policy run live, in Genesis's own 3D window, use the short script in [Spec Files](specs.md#play-back-a-policy).

### Log to Weights & Biases

The studio can also send an experiment's runs to [Weights & Biases](https://wandb.ai), with their metrics, videos and checkpoints. Quit the studio, add wandb to it, and log in once:

```bash
uv tool install --upgrade --python 3.12 --torch-backend auto "genesis-forge-studio[wandb]"
uvx wandb login
```

This command removes any other packages you've added to the studio, so [include them in it](#add-packages) too. If you installed the studio with pip, run `pip install "genesis-forge-studio[wandb]"` and `wandb login` instead.

Then enter a project name under **wandb_project** in the experiment's training settings, under **Training**. The studio's own charts and TensorBoard work the same as before.

!!! note

    RSL-RL also uploads a copy of your uncommitted code changes, so each run can be reproduced. Check who can see the project before you use it with private code.

## Deploy to a robot

When a policy is ready for a real robot, choose **Deploy** on the run's page. Pick a checkpoint, and what to download:

- **Bundle only:** the `.gfb` file on its own, for a robot that already has a control program. It holds the policy, and how to use it.
- **Robot starter kit:** a zip file with the policy and a Python script that runs it. The script is written for your environment, so the only parts left to fill in are reading your robot's sensors and moving its motors. Start with this one if your robot doesn't have a control program yet.

The studio builds the environment again and checks that the exported policy gives the same actions as the trained one, so it can take a minute. If they don't match, you get an error instead of a download.

It also warns you about anything to sort out before you run it on the robot. For example, most robots can't measure their own linear velocity, so a policy that observes it won't work without an estimate.

[Deploy to Robot](../guide/deployment.md) explains how to run the policy, and what to check when the robot doesn't behave the way it did in training. To deploy a code experiment, use the short script on that page.

## Export to code

When your environment needs something the studio can't do, or you'd just rather work in code, choose **More**, then **Export to code**. The studio writes your experiment out as a project folder, like the [examples](../guide/examples.md):

| File             | What it is                                                                |
| ---------------- | ------------------------------------------------------------------------- |
| `environment.py` | Your environment, as a `ManagedEnvironment` with its managers written out |
| `train.py`       | Trains it, with the same settings as in the studio                        |
| `eval.py`        | Plays back a trained policy                                               |
| `pyproject.toml` | The project's dependencies                                                |

The exported code doesn't read the original experiment, so from then on, the code is what you change. The studio lists the folder as a code experiment, so you can still train it and watch it there.

The policies you've already trained stay with the original, so train the project once before you run `eval.py`. If you train it in the studio, give `eval.py` the run's name, which is `studio-` and the ID at the top of the run's page:

```bash
uv run ./eval.py -e studio-20261205-202925-9022
```

## Work with an AI assistant

The studio has an [MCP](https://modelcontextprotocol.io) server built in, so an AI assistant like Claude Code can help with your environment. It works on the same experiments you see in the studio: it can read, change and delete the ones you built, look up the built-in functions, write your own, check the build, start and watch training runs, deploy a run to a robot, and export an experiment to code.

To add it to Claude Code on a Mac or Linux:

```bash
claude mcp add genesis-forge-studio -- "$(which gf-studio)" mcp
```

On Windows, in PowerShell:

```powershell
claude mcp add genesis-forge-studio -- "$((Get-Command gf-studio).Source)" mcp
```

Claude uses the studio you have open. If it isn't running, Claude starts it in the background when it needs it, and you can open it with `gf-studio`.

For a studio on a remote training machine, connect over HTTP instead, through the same [SSH tunnel](#use-a-remote-training-machine):

```bash
claude mcp add --transport http genesis-forge-studio http://127.0.0.1:8765/mcp
```

Then ask for what you need, like:

- "My Go2 falls over in the first second. What would you change?"
- "Write a reward that penalizes the base tilting, try it on the robot, and add it with a weight of -1."
- "Train it for 200 iterations on the GPU and tell me how the reward looks."

When the assistant saves an experiment you have open, the studio loads the change. If you have edits of your own that aren't saved, it asks you first. **Load it** takes the assistant's version, and Undo takes you back to yours. **Keep mine** keeps your edits, which replace the file when you save.

## Running the studio

### Quit the studio

Close the studio's window to quit it. If a run is training, that stops it, so the studio asks you first.

If the studio is in a browser tab, it depends on how you started it:

- **From your apps:** closing the last tab quits it, since there's no other sign that it's still running.
- **With `gf-studio` in a terminal:** it goes on without the tab, and so does your run. Run `gf-studio` again to get back to it, or press Ctrl+C in the terminal to quit.

### Update or uninstall

To update the studio, quit it and run the [install command](#install-and-start) again. To uninstall it, run `uv tool uninstall genesis-forge-studio` and delete the app.

If you installed it with pip, use `pip install --upgrade genesis-forge-studio` and `pip uninstall genesis-forge-studio` instead.

### Add packages

The installer keeps the studio apart from your other Python packages, so your own functions can't import them. To use a package like scipy in a reward, quit the studio and add the package with `--with`:

```bash
uv tool install --upgrade --python 3.12 --torch-backend auto --with scipy genesis-forge-studio
```

!!! warning "Caution"

    The install command removes the packages you added. If you've added any, including wandb, run your own `uv tool install` command to update the studio.

    Put everything you've added in the one command, like `--with scipy "genesis-forge-studio[wandb]"`.

### Command-line options

| Option                  | What it does                                                                                                                    |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `-w`, `--workspace DIR` | Open this folder as the workspace, instead of the last one.                                                                     |
| `--browser`             | Open in a browser tab, instead of a window of its own.                                                                          |
| `--no-browser`          | Don't open a window or a tab.                                                                                                   |
| `-p`, `--port PORT`     | Use this port. The default is 8765, or any free port if another app is using 8765.                                              |
| `--separate`            | Start another studio while one is running, like for a second GPU. Each needs its own workspace.                                 |
| `--host HOST`           | Let other computers reach the studio at this address. Read the caution below the table first.                                   |
| `--allow-host NAME`     | With `--host`, another name people reach this computer by, like `studio.example.com`. The studio refuses names it doesn't know. |

!!! warning "Caution"

    By default, only your own computer can reach the studio. If you change that with `--host`, anyone who can reach it can run code on your computer, because the studio doesn't ask for a password.

    To use the studio from another computer, [connect over SSH](#use-a-remote-training-machine) instead.

### Use a remote training machine

You can run the studio on a machine with a better GPU, and use it from your own computer. This needs SSH access to the training machine.

First, start the studio on the training machine:

```bash
gf-studio --no-browser --port 8765
```

Then run this on your own computer, which connects its port 8765 to the studio's. Leave it running, and open [http://127.0.0.1:8765](http://127.0.0.1:8765) in your browser:

```bash
ssh -L 8765:127.0.0.1:8765 my-training-machine
```

### Where it keeps your files

The studio keeps its run history, logs and checkpoints in a `.studio/` folder in the workspace. You'll probably want to add it to your `.gitignore`. The checkpoints of a code experiment go in the project's own `logs/` folder instead.

The studio remembers your workspaces in `~/.config/genesis-forge-studio/settings.json` (or under `$XDG_CONFIG_HOME`, if you've set it).

## What it can't do yet

- **Train with another library.** Specs only train with [RSL-RL](https://github.com/leggedrobotics/rsl_rl). A code experiment can use any library.
- **Train a finished run for longer.** You can only [resume a run](#resume-a-run) that didn't finish. In code, you can [continue training](../guide/training.md#continue-training) from any checkpoint.
- **Run a trained policy live.** The studio only shows the videos recorded during training. To watch a policy in Genesis's own 3D window, [play it back](specs.md#play-back-a-policy) with a short script.
- **Deploy a code experiment.** Use the script in [Deploy to Robot](../guide/deployment.md).

## Troubleshooting

### A run failed

The error is at the end of **Output**, on the run's page. **Check build** finds many of the same problems in a few seconds, without starting a run.

### Out of memory

Lower **Environments** when you start the run, or set **Device** to **CPU**.

### Training stops with a NaN error

This can happen now and then on a Mac. Start the run again, and it will usually finish. See [Training and Evaluating](../guide/training.md#training-stops-with-a-nan-error) for more.

### "The studio can't run this experiment"

The message says what's wrong. For code, it's usually an option that `train.py` doesn't accept. See [Train your own code](#train-your-own-code).

### An experiment isn't in the menu

Check that it's in the workspace, no more than three folders deep, and that it's named the way [Experiments](#experiments) describes.

### There's no video

The first one shows up once training reaches its first recording. If it never does, check in the Build view that the camera is on, under **Scene**, and that **video** is set in the training settings, under **Training**.

### A run says "interrupted"

The studio stopped while the run was training or waiting. Its checkpoints are kept, so you can [resume it](#resume-a-run). If there's no **Resume** button, it stopped before it saved a checkpoint, and you'll need to start a new run.

## Next steps

- [Designing Rewards](../guide/rewards.md): what makes a reward work, and how to write your own.
- [Spec Files](specs.md): the file format the studio saves experiments in, and how to use one in your own Python.
- [Training and Evaluating](../guide/training.md): training from the command line, once you've exported to code.
- [Deploy to Robot](../guide/deployment.md): run your trained policy on a real robot.
