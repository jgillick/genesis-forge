# Genesis Forge Studio

Build, train and watch your robot learn, all in one place. Genesis Forge Studio is an app for
[Genesis Forge](https://github.com/jgillick/genesis-forge) that runs on your computer. You can put
together a whole training environment without writing code, and export it as a plain Python project
whenever you want to.

## Install

Install it into the same environment as your Genesis Forge project:

```bash
pip install genesis-forge-studio
```

Or with uv:

```bash
uv add genesis-forge-studio
```

This installs Genesis Forge too, if you don't have it yet. The studio runs on macOS and Linux, and
you'll need Python 3.10 or newer. The exact versions depend on [Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html),
and uv or pip will tell you if yours isn't supported. To train code experiments, you'll also need
[uv](https://docs.astral.sh/uv/), which the studio runs them with.

To run it from a checkout of the repository instead, see [Developing the frontend](#developing-the-frontend).

## Start it

```bash
gf-studio                     # serves http://127.0.0.1:8765, for the workspace opened last
gf-studio --workspace ./my-experiments --port 9000
```

The first time, it asks for a workspace in the browser. It remembers the workspaces opened in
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
Connect it while the studio is running:

```bash
claude mcp add --transport http genesis-forge-studio http://127.0.0.1:8765/mcp
```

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
