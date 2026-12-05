# Genesis Forge Studio

A local web app for running and watching [Genesis Forge](https://github.com/jgillick/genesis-forge) experiments.

```bash
gf-studio                     # serves http://127.0.0.1:8765 for the current directory
gf-studio --workspace ./my-experiments --port 9000
```

It finds two kinds of experiment in the workspace, and in the repo's `examples/` when it is run
from a Genesis Forge checkout:

- **Code**: a folder with an `environment.py` and a `train.py`, like the examples. It runs as
  `train.py -n <envs> -i <iterations> -d <device> -e <experiment name>`.
- **Spec**: a `spec.json`, or any JSON file in a `specs/` folder, describing the environment as
  JSON (see `genesis_forge.spec`).

Each run shows its progress, reward and episode length charts (or every metric), the latest
training video, and TensorBoard, proxied at `/tensorboard/`.

Studio state (the run index, logs, and spec runs) is kept in `<workspace>/.studio/`.

## Developing the frontend

```bash
make studio        # build the frontend into genesis_forge_studio/static/
make studio-dev    # Vite dev server on :5173, proxying the API to gf-studio on :8765
```
