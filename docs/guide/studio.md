# Genesis Forge Studio

Genesis Forge Studio is an app that runs on your computer. You can build an environment, train it, and watch it learn, all without writing code. When you'd rather work in code, you can export it as a plain Python project, like the [examples](examples.md).

![The studio's builder, with the Go2 robot](../media/studio/builder.jpg)

## Install and start

On a Mac with Apple silicon, or on Linux:

```bash
curl -LsSf https://docs.genesisforge.io/en/latest/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://docs.genesisforge.io/en/latest/install.ps1 | iex
```

This adds the studio to your apps, and you can also start it with `gf-studio`. You don't need Python or a virtual environment first: it installs [uv](https://docs.astral.sh/uv/), which gives the studio its own. To update the studio, quit it and run the same command again. To uninstall it, run `uv tool uninstall genesis-forge-studio` and delete the app.

!!! note "Windows"
    We haven't tested training on a GPU in Windows yet.

??? note "Install with pip instead"
    Install the studio into your project's environment if your own reward functions use other packages that you've installed there:

    ```bash
    pip install genesis-forge-studio
    gf-studio
    ```

    `gf-studio shortcut` adds it to your apps. On Windows, pip installs a version of PyTorch that only uses the CPU. To train on an NVIDIA GPU, install the CUDA version with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

It opens in a window of its own if you have Chrome, Edge, Brave or Chromium, and in a browser tab if you don't. The first time, it asks you to pick a workspace: the folder where it looks for experiments and keeps its own files. **Choose a folder…** opens your computer's own folder dialog. After that, it opens to the workspace you used last. To change workspaces, open the menu at the top left and click **Switch…**, where the workspaces you've opened before are listed too.

!!! warning "Workspaces from someone else"
    A workspace can have Python code in it, like your own reward functions, and the studio runs that code when you open, check or train an experiment. The first time you open a workspace that has some, the studio asks if you trust it. If you got the workspace from someone else, look at its `.py` files and specs before you click **Trust**.

The studio remembers your workspaces in `~/.config/genesis-forge-studio/settings.json` (or under `$XDG_CONFIG_HOME`, if you've set it).

| Option | What it does |
|--------|--------------|
| `-w`, `--workspace DIR` | Open this folder as the workspace, instead of the last one. |
| `--browser` | Open in a browser tab, instead of a window of its own. |
| `--no-browser` | Don't open a window or a tab. |
| `-p`, `--port PORT` | Serve on this port. The default is 8765, or any free port if another app has that one. |
| `--separate` | Start another studio while one is running, like for a second GPU. Each needs its own workspace. |
| `--host HOST` | Serve on another address. See the caution below. |
| `--allow-host NAME` | With `--host`, another name people reach this computer by, like `studio.example.com`. The studio refuses names it doesn't know. |

!!! warning "Caution"
    The studio has no login, and it runs code on your computer. Leave `--host` at its default, `127.0.0.1`, which only your own computer can reach. To use the studio on a remote training machine, start it there with `--no-browser --port 8765`, and forward the port over SSH:

    ```bash
    ssh -L 8765:127.0.0.1:8765 my-training-machine
    ```

The studio keeps its run history, logs and checkpoints in a `.studio/` folder in the workspace. You'll probably want to add it to your `.gitignore`.

### Quit the studio

Close the studio's window to quit it. If a run is training, that stops the run, so it asks you first.

In a browser tab, the studio keeps running when you close the tab. To quit it, open the menu at the top left and choose **Quit Studio**, or press Ctrl+C in its terminal.

If the studio is already running, `gf-studio` opens it again instead of starting another.

### From the repository

If you're working on Genesis Forge itself, build the studio's frontend once, then start it with `uv`:

```bash
just studio
uv run gf-studio --workspace .
```

When the workspace is in the repository, the studio also lists the repository's examples.

## Experiments

An experiment is one environment you train. Pick one from the menu at the top left. The studio finds two kinds in your workspace:

- **Specs:** a `spec.json`, or any JSON file in a `specs/` folder. A spec describes the whole environment as JSON, and the studio builds and edits it for you.
- **Code:** a folder with an `environment.py` and a `train.py`, like the examples. The studio can train and watch these, but you edit them in your own editor.

To start a new spec, choose **+ New spec** from the same menu. You can start from a robot on a flat plane, or from a copy of a spec you already have. It's saved in the workspace's `specs/` folder.

## Build an environment

The **Build** view has three parts:

- **On the left:** the parts of your environment, grouped by what they do.
- **In the middle:** your robot, in 3D.
- **On the right:** the settings of whatever you've picked on the left.

| Group | What's in it |
|-------|--------------|
| Robot and world | The robot, the [terrain](managers/terrain.md), the camera that records videos, and the simulation settings |
| How it moves | The [actuators](managers/actuator.md) and [actions](managers/action.md) |
| What it senses | The [observations](managers/observation.md) and [contacts](managers/contact.md) |
| What it's asked to do | The [commands](managers/command.md), like a target velocity |
| What it learns from | The [rewards](managers/reward.md) and [terminations](managers/termination.md) |
| During episodes | [Events](managers/event.md): randomizing each robot at startup, placing it at the start of each episode, and pushes during one |
| Watching | [Monitors](managers/monitor.md), which log values like the power your motors draw |
| Training | The training settings, and your own Python modules |

A group only shows once it has something in it. Every manager from Genesis Forge is in **+ Add a manager…**, below the groups, with a line about what it does.

Your edits aren't saved until you save them, with **Save** or ⌘S (Ctrl+S on Linux and Windows). Undo and redo are next to it. The status beside them shows any problems the studio finds in the spec, such as a reward that's missing a required setting.

### Pick a robot

Choose **Robot** in the list on the left. You can start from one of Genesis's own robots, like the Unitree Go2 or ANYmal C, or choose **Browse…** to use your own URDF or MJCF file.

The 3D view shows your robot as Genesis loads it. To see its links and joints, choose **Show** at the bottom right. **X-ray** lets you see through the robot, which helps when you're picking out a link.

To add a sensor, choose **+ Add a sensor…** under the robot in the list on the left, or click a link and choose **IMU**, **Raycaster** or **Contact**. Then drag it into place, or pick where it goes in **Mounted on**. If your MJCF model marks where a sensor goes with a `<site>`, the site shows as a small purple diamond, and under its link in **Show**. Pick it in **Mounted on**, or click it, to put a sensor exactly there (see [MJCF Sites](../api/other/mjcf.md)).

### Add obstacles

To put obstacles, a goal or anything else in the scene, choose **+ Add objects…** under **Terrain**, and pick a box, sphere or cylinder. Set **Count** for a group of them, and add colors, which the objects take in turn. They start in a row in front of the robot.

To move them around for each episode, add a reset event, like `randomize_annulus_position`, and choose the group as its **Entity**. The event runs once for each object in the group. Wherever a manager takes a list of entities, like the contact manager's `with_entity` or the `keep_clear` reward, the group fits there too.

### Pose it

![Posing the robot's front leg](../media/studio/pose.jpg)

Choose **Pose** at the bottom left of the 3D view, and drag the sliders to move each joint. To make the pose your robot's starting pose, choose **Save to actuator_manager**. That writes it to the [actuator manager's](managers/actuator.md) `default_pos`, which is where the joints go back to on every reset.

Below the sliders, the studio works out how high your robot needs to be to stand on the ground in this pose. **Place on ground** sets its starting height to that. When you pick a new robot, the studio does this for you.

### Add rewards, observations and terminations

![Searching the built-in rewards](../media/studio/add_reward.jpg)

Open **Rewards**, choose **+ Add a reward…**, and search by name or tag. The tags group the functions by what they're about, like `posture`, `motion` or `contact`, so you can find what's there without knowing the names. Each function shows the first line of its documentation, so you can see what it does before you add it.

Once it's added, set its weight and its settings in the panel on the right. Observations and terminations work the same way.

### Write your own

![Writing a reward in the studio](../media/studio/code_editor.jpg)

When none of the built-in functions fit, search for "write" and choose **Write your own reward…**. The studio opens a Python file next to your spec, `my_rewards.py`, with a new reward ready to fill in:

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

These are ordinary Genesis Forge [MDP functions](rewards.md), so anything you write here works in a code project too.

**Try it** runs your function once on the robot, posed as it is in the 3D view, and shows what it returned. If it fails, it shows the error and the line it happened on. The first try builds the environment, which takes a few seconds.

**Use new_reward here** adds it to your rewards. From then on, it's in the search like the built-in ones.

### Check the build

Some problems only show up when Genesis builds the environment, like a link name your robot doesn't have. **Check build** builds your environment once, on the CPU, and shows anything that went wrong. It's much quicker than finding out from a failed training run.

### The spec file

A spec is plain JSON, so you can read it, keep it in git, and see what changed between two versions. **{} JSON** shows it in the studio. Here's part of the reward manager from [examples/basic/spec.json](https://github.com/jgillick/genesis-forge/blob/main/examples/basic/spec.json):

```json
{
  "id": "reward_manager",
  "class": "RewardManager",
  "args": {
    "cfg": {
      "height_target": {
        "weight": -50,
        "fn": {"$fn": "rewards.base_height", "args": {"target_height": 0.3}}
      }
    }
  }
}
```

You can also build an environment from a spec in your own Python, without the studio:

```python
from genesis_forge.spec import SpecEnvironment

env = SpecEnvironment.from_file("spec.json", num_envs=4096)
```

## Train

![Starting a training run](../media/studio/train.jpg)

Choose **Train** at the top right. Set the number of environments, the number of iterations, and whether to train on the GPU or the CPU, then choose **Start run**. The defaults come from the **Training** settings in the Build view, where you can also choose how often to record a video.

A run trains the spec as it's saved, so save your edits first. Runs share one GPU, so the studio runs one at a time and queues the rest.

## Watch it learn

![A training run](../media/studio/run.jpg)

The **Runs** view shows each run of the experiment, newest first. For the one you pick, it shows:

- **Progress:** the iteration it's on, and about how long it has left. **Stop** ends it early, and the checkpoints saved so far are kept.
- **Charts:** the mean reward and episode length, updating as it trains. **Show all metrics** adds a chart for every value training logs, including each of your rewards and terminations on their own.
- **Latest video:** the newest recording, which switches to the next one when it's ready. Earlier videos are in the menu above it.
- **Output:** everything the training script printed.
- **Trained with:** what the run trained, so you can come back to it later. That's the random seed, the git commit and any uncommitted changes, the spec as it was when the run started, and where its checkpoints and logs are. **View as trained** opens that version of the spec.

**Open TensorBoard** opens TensorBoard for all your runs, if you want to compare them side by side.

### Log to Weights & Biases

The studio can also send a spec's runs to [Weights & Biases](https://wandb.ai), with their metrics, videos and checkpoints. Install wandb with the studio, and log in once:

```bash
pip install "genesis-forge-studio[wandb]"
wandb login
```

Then enter a project name under **wandb_project** in the spec's **Training** settings. The studio's own charts and TensorBoard work the same as before.

!!! note

    rsl_rl also uploads a copy of your uncommitted code changes, so each run can be reproduced. Check who can see the project before you use it with private code.

## Deploy to a robot

When a policy is ready for a real robot, choose **Deploy** on the run's page. Pick a checkpoint, and what to download:

- **Bundle only:** the `.gfb` file on its own, for a robot that already has a control program. It holds the policy, and how to use it.
- **Robot starter kit:** a zip file with the policy and a Python script that runs it. The script is written for your environment, so the only parts left to fill in are reading your robot's sensors and moving its motors. Start with this one if your robot doesn't have a control program yet.

The studio builds the environment again and checks that the exported policy gives the same actions as the trained one, so it can take a minute. If they don't match, you get an error instead of a download.

It also warns you about anything to sort out before you run it on the robot. For example, most robots can't measure their own linear velocity, so a policy that observes it won't work without an estimate.

[Deploy to Robot](deployment.md) explains how to run the policy, and what to check when the robot doesn't behave the way it did in training. To deploy a code experiment, use the short script on that page.

## Export to code

When your environment needs something the studio can't do, or you'd just rather work in code, choose **Export to code**. The studio writes your spec out as a project folder, like the [examples](examples.md):

| File | What it is |
|------|------------|
| `environment.py` | Your environment, as a `ManagedEnvironment` with its managers written out |
| `train.py` | Trains it, with the same settings as the spec |
| `eval.py` | Plays back a trained policy |
| `pyproject.toml` | The project's dependencies |

The exported code doesn't read the spec, so from then on, the code is what you change. The studio lists the folder as a code experiment, so you can still train it and watch it there.

## Work with an AI assistant

The studio has an [MCP](https://modelcontextprotocol.io) server built in, so an AI assistant like Claude Code can help with your environment. It works on the same experiments you see in the studio: it can read and change your specs, look up the built-in functions, write your own, check the build, start and watch training runs, deploy a run to a robot, and export a spec to code.

Add it to Claude Code:

```bash
claude mcp add genesis-forge-studio -- "$(which gf-studio)" mcp
```

In PowerShell on Windows, use `"$((Get-Command gf-studio).Source)"` in place of `"$(which gf-studio)"`.

Claude uses the studio you have open. If it isn't running, Claude starts it in the background when it needs it, and you can open it with `gf-studio`.

For a studio on a remote training machine, connect over HTTP instead, through the same [SSH tunnel](#install-and-start):

```bash
claude mcp add --transport http genesis-forge-studio http://127.0.0.1:8765/mcp
```

Then ask for what you need, like:

- "My Go2 spec falls over in the first second. What would you change?"
- "Write a reward that penalizes the base tilting, try it on the robot, and add it with a weight of -1."
- "Train it for 200 iterations on the GPU and tell me how the reward looks."

When the assistant saves a spec you have open, the studio loads the change. If you have edits of your own that aren't saved, it asks you first. **Load it** takes the assistant's version, and Undo takes you back to yours. **Keep mine** keeps your edits, which replace the file when you save.

## Next steps

- [Designing Rewards](rewards.md): what makes a reward work, and how to write your own.
- [Training and Evaluating](training.md): training from the command line, and playing back a policy.
- [Deploy to Robot](deployment.md): run your trained policy on a real robot.
