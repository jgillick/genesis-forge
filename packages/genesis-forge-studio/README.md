# Genesis Forge Studio

Build, train and watch your robot learn, all in one place. Genesis Forge Studio is an app for
[Genesis Forge](https://github.com/jgillick/genesis-forge) that runs on your computer. You can put
together a whole training environment without writing code, and export it as a plain Python project
whenever you want to.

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

It opens in a window of its own if you have a browser built on Chromium, like Chrome or Edge, and in
a browser tab if you don't. Closing the window quits the studio, after asking if a run is training.
Closing a tab leaves it running. There's one studio at a time, so running `gf-studio` again opens the
one that's running. Use `--separate` to start another.

The first time, it asks for a workspace. It remembers the workspaces opened in
`$XDG_CONFIG_HOME/genesis-forge-studio/settings.json` (`~/.config` by default), and can switch
between them while it runs.

It finds two kinds of experiment in the workspace, and in the repo's `examples/` when the
workspace is in a Genesis Forge checkout:

- **Code**: a folder with an `environment.py` and a `train.py`, like the examples. It runs as
  `train.py -n <envs> -i <iterations> -d <device> -e <experiment name>`.
- **Spec**: a `spec.json`, or any JSON file in a `specs/` folder, describing the environment as
  JSON (see `genesis_forge.spec`).

Each run shows its progress, reward and episode length charts (or every metric), the latest
training video, and TensorBoard, proxied at `/tensorboard/`. When a spec's run has trained, **Deploy**
downloads its policy for a real robot.

A workspace can hold Python code, which the studio runs when it opens, checks or trains an
experiment. It asks if you trust the workspace first, and runs none of its code until you do.

Studio state (the run index, logs, and spec runs) is kept in `<workspace>/.studio/`.

## AI assistants (MCP)

The studio serves an MCP server at `/mcp`, so an assistant like Claude Code can work on the
same experiments: read and save specs, search the function catalog, write and try your own
functions, check the build, start and watch runs, deploy a run to a robot, and export a spec to code.
Connect it with:

```bash
claude mcp add genesis-forge-studio -- "$(which gf-studio)" mcp
```

In PowerShell on Windows, use `"$((Get-Command gf-studio).Source)"` in place of `"$(which gf-studio)"`.

`gf-studio mcp` passes tool calls on to the studio that's running, and starts one in the background
if there isn't one. For a studio on another computer, connect to its `/mcp` address over HTTP.

The tools are in `genesis_forge_studio/mcp_tools/`. Each calls the same `Studio` methods as
the routes, and `/mcp` goes through the same host and origin check. An assistant can't trust a
workspace for you. An open spec reloads when
its file changes, and asks first when it has unsaved edits.

## Developing the frontend

In a checkout, the frontend has to be built once before `gf-studio` can serve it. You'll need
Node.js 22.13 or newer for this:

```bash
uv sync
uv run just studio        # build the frontend into genesis_forge_studio/static/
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
