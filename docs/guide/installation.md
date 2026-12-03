# ⚙️ Installation

This guide will help you install Genesis Forge and its dependencies.

## Prerequisites

Before installing Genesis Forge, ensure you have:

- Python >=3.10,<3.14
- pip package manager

(Optional) CUDA-compatible GPU for faster training

## Installing Genesis Forge

### From PyPI

The easiest way to install Genesis Forge is via pip:

```shell
pip install genesis-forge
```

### From Source

To install the latest development version from source:

```shell
git clone https://github.com/jgillick/genesis-forge.git
cd genesis-forge
pip install -e packages/genesis-forge-runtime -e packages/genesis-forge
```
