# Genesis Forge Studio

A local web app for running and watching [Genesis Forge](https://github.com/jgillick/genesis-forge) experiments.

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
training video, and TensorBoard, proxied at `/tensorboard/`.

Studio state (the run index, logs, and spec runs) is kept in `<workspace>/.studio/`.

## AI assistants (MCP)

The studio serves an MCP server at `/mcp`, so an assistant like Claude Code can work on the
same experiments: read and save specs, search the function catalog, write and try your own
functions, check the build, start and watch runs, and export a spec to code. Connect it while the studio is running:

```bash
claude mcp add --transport http genesis-forge-studio http://127.0.0.1:8765/mcp
```

The tools are in `genesis_forge_studio/mcp_server.py`. Each calls the same `Studio` methods as
the routes, and `/mcp` goes through the same host and origin check. An open spec reloads when
its file changes, and asks first when it has unsaved edits.

## Developing the frontend

```bash
make studio        # build the frontend into genesis_forge_studio/static/
make studio-dev    # Vite dev server on :5173, proxying the API to gf-studio on :8765
```
