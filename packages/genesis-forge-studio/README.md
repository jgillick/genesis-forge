# Genesis Forge Studio

Build, train and watch your robot learn, all in one place. Genesis Forge Studio is an app for
[Genesis Forge](https://github.com/jgillick/genesis-forge) that runs on your computer. You can put
together a whole training environment without writing code, and export it as a plain Python project
whenever you want to.

👋 **[Your first robot](https://docs.genesisforge.io/en/latest/studio/first_robot.html)** &nbsp;·&nbsp; 📖 **[Studio guide](https://docs.genesisforge.io/en/latest/studio/guide.html)**

![The studio's builder, with the Go2 robot](https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/studio/builder.jpg)

## Install

On a Mac with Apple silicon, or on Linux:

```bash
curl -LsSf https://docs.genesisforge.io/en/latest/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://docs.genesisforge.io/en/latest/install.ps1 | iex
```

This installs the studio with its own Python, and adds it to your apps. Run it again to update.
To uninstall it, run `uv tool uninstall genesis-forge-studio` and delete the app.

Or install it into your Genesis Forge project's environment, which lets your own functions use the
packages installed there:

```bash
pip install genesis-forge-studio   # or: uv add genesis-forge-studio
gf-studio shortcut                 # adds it to your apps
```

That installs Genesis Forge too, if you don't have it yet. You'll need Python 3.10 or newer. The
exact versions depend on [Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html),
and uv or pip will tell you if yours isn't supported. To train code experiments, you'll also need
[uv](https://docs.astral.sh/uv/), which the studio runs them with.

GPU training on Windows is untested.

To run it from a checkout of the repository instead, see [Developing the frontend](#developing-the-frontend).

## Start it

```bash
gf-studio                     # opens the workspace opened last
gf-studio --workspace ./my-experiments --port 9000
```

It opens in a window of its own. On Linux, that takes a browser built on Chromium, like Chrome or
Edge, and without one it opens in a browser tab. Closing the window quits the studio, after asking
if a run is training. Closing a tab leaves it running, unless you opened the studio from its icon.
There's one studio at a time, so running `gf-studio` again opens the one that's running. Use
`--separate` to start another.

The first time, it asks for a workspace, which is the folder where it looks for your experiments.
After that, it opens the one you used last, and you can switch between them from the menu at the top
left. The list is saved in `~/.config/genesis-forge-studio/settings.json` (or under
`$XDG_CONFIG_HOME`, if you've set it).

It finds two kinds of experiment in the workspace, and in the repo's `examples/` when the
workspace is in a Genesis Forge checkout:

- **From your code**: a folder with an `environment.py` and a `train.py`, like the examples. It runs as
  `train.py --num_envs <envs> --max_iterations <iterations> --device <device> --exp_name <name>`, so
  the script has to accept those four options, and save its logs to `logs/<name>`.
- **Built in the studio**: a `spec.json`, or any JSON file in a `specs/` folder, describing the
  environment as JSON (see `genesis_forge.spec`).

Each run shows its progress, reward and episode length charts (or every metric), the latest
training video, and TensorBoard. When a policy you built in the studio is ready for a real robot, **Deploy**
downloads it, with a script to run it. Runs can also log to
[Weights & Biases](https://docs.genesisforge.io/en/latest/studio/guide.html#log-to-weights-biases).

A workspace can hold Python code, which the studio runs when it opens, checks or trains an
experiment. It asks if you trust the workspace first, and runs none of its code until you do.

The studio keeps its run history, and the logs and checkpoints of what you build in the studio, in the workspace's
`.studio/` folder.

## AI assistants (MCP)

The studio serves an MCP server at `/mcp`, so an assistant like Claude Code can work on the
same experiments: read, save and delete the ones you built, search the function catalog, write and try your own
functions, check the build, start and watch runs, deploy a run to a robot, and export one to code.
To add it to Claude Code on a Mac or Linux:

```bash
claude mcp add genesis-forge-studio -- "$(which gf-studio)" mcp
```

On Windows, in PowerShell:

```powershell
claude mcp add genesis-forge-studio -- "$((Get-Command gf-studio).Source)" mcp
```

`gf-studio mcp` passes tool calls on to the studio that's running, and starts one in the background
if there isn't one. For a studio on another computer, connect to its `/mcp` address over HTTP.

Only you can trust a workspace, so an assistant can't do that for you. When it changes an experiment you have
open, the studio loads the change, and asks first if you have unsaved edits.

## Security

By default, only your own computer can reach the studio. If you change that with `--host`, anyone who
can reach it can run code on your computer, because the studio doesn't ask for a password. To use it
on a remote training machine, [forward its port over SSH](https://docs.genesisforge.io/en/latest/studio/guide.html#use-a-remote-training-machine).

## Developing the frontend

In a checkout, the frontend has to be built once before `gf-studio` can serve it. You'll need
Node.js 22.13 or newer for this:

```bash
uv sync
uv run just studio-build  # build the frontend into genesis_forge_studio/static/
uv run gf-studio
```

To work on it, use the dev server, which reloads as you edit:

```bash
uv run just studio-dev    # Vite dev server on :5173, proxying the API to gf-studio on :8765
```

Before you send a pull request, run the checks that CI runs on the frontend. They cover types,
ESLint, Prettier and the tests:

```bash
uv run just studio-check
```

Prettier fixes the formatting for you with `npm run format`, from the `frontend/` folder.

`just build-studio` builds the package into `dist/`, with the frontend in it.

The MCP tools are in `genesis_forge_studio/mcp_tools/`. Each calls the same `Studio` methods as the
API's routes, and `/mcp` goes through the same host and origin check.
