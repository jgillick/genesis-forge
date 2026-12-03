"""
Render a picture of every debug marker, for the debug visualizer guide.

Each marker is drawn on its own and saved as ``docs/media/debug_markers/<name>.png``. Run
it again whenever a marker is added or its look changes:

    uv run python packages/genesis-forge/scripts/render_debug_markers.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import genesis as gs
import torch
import trimesh
from PIL import Image

from genesis_forge.debug import DebugVisualizer

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = REPO_ROOT / "docs" / "media" / "debug_markers"

SPACING = 3.0  # meters between markers, so each picture shows only one


def draw_markers(debug: DebugVisualizer) -> list[str]:
    """Draw each marker at its own spot along x, and return their names in order."""

    def at(i: int, z: float = 0.0) -> torch.Tensor:
        return torch.tensor([[i * SPACING, 0.0, z]])

    debug.arrow(radius=0.02, color=(1.0, 0.2, 0.2, 1.0)).update(
        at(0, 0.1), torch.tensor([[0.6, 0.3, 0.3]])
    )
    debug.sphere(radius=0.1, color=(0.2, 0.6, 1.0, 1.0)).update(at(1, 0.1))
    debug.arc(radius=0.4, max_sweep=math.pi, color=(1.0, 0.6, 0.0, 1.0)).update(
        at(2, 0.05), torch.tensor([2.0]), torch.tensor([0.0])
    )
    debug.frame(axis_length=0.5).update(at(3, 0.05))

    box = trimesh.creation.box(extents=(0.3, 0.3, 0.3))
    box.visual = trimesh.visual.ColorVisuals(box, vertex_colors=(1.0, 1.0, 0.0, 1.0))
    yaw = math.pi / 8
    quat = torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])
    debug.mesh(box).update(at(4, 0.2), quat)
    return ["arrow", "sphere", "arc", "frame", "mesh"]


def main():
    """Build a scene, draw every marker, and save a picture of each."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cpu", action="store_true", help="Render on the CPU")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=320)
    args = parser.parse_args()

    gs.init(logging_level="warning", backend=gs.cpu if args.cpu else gs.gpu)
    scene = gs.Scene(show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    camera = scene.add_camera(
        res=(args.width, args.height), fov=40, GUI=False, debug=True
    )
    scene.build(n_envs=1)

    # Just enough of an environment for the markers
    env = SimpleNamespace(scene=scene, num_envs=1, dt=0.02, step_count=0)
    names = draw_markers(DebugVisualizer(env))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        x = i * SPACING
        camera.set_pose(
            pos=(x + 0.9, -1.2, 1.0), lookat=(x, 0.0, 0.15), up=(0.0, 0.0, 1.0)
        )
        rgb, *_ = camera.render(rgb=True)
        path = OUTPUT_DIR / f"{name}.png"
        Image.fromarray(rgb).save(path)
        print(f"{name:<8} -> {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
