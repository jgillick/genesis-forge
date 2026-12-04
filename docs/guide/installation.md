# ⚙️ Installation

This guide will help you install Genesis Forge and its dependencies.

## Prerequisites

Before installing Genesis Forge, ensure you have:

- Python 3.10 or newer. The exact versions depend on [Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html), and uv or pip will tell you if yours isn't supported.
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

(Optional) CUDA-compatible GPU for faster training

## Installing Genesis Forge

### With uv (recommended)

Add Genesis Forge to your [uv](https://docs.astral.sh/uv/) project:

```shell
uv add genesis-forge
```

If you don't have a project yet, create one first:

```shell
uv init my-robot
cd my-robot
uv add genesis-forge
```

### With pip

```shell
pip install genesis-forge
```

### From Source

To install the latest development version from source:

```shell
git clone https://github.com/jgillick/genesis-forge.git
cd genesis-forge
uv sync
```

Or with pip:

```shell
pip install -e packages/genesis-forge-runtime -e packages/genesis-forge
```
