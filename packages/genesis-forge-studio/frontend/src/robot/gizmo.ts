// Changes to three.js's drag handles
import type * as THREE from "three";

/** Whether dragging a sensor moves it or turns it. */
export type GizmoMode = "translate" | "rotate";

// The parts of three.js's TransformControls that keepArrowsOnTheirAxes changes, which its types leave out
type GizmoHandle = THREE.Object3D & { tag?: string };
type GizmoGroups = Record<string, THREE.Object3D>;
type Gizmo = THREE.Object3D & { mode: string; picker: GizmoGroups; gizmo: GizmoGroups };

const patchedGizmos = new WeakSet<THREE.Object3D>();
// A handle scaled below this is one three.js has hidden
const HIDDEN_HANDLE_SCALE = 1e-9;

/**
 * Keep the gizmo's move arrows on the positive ends of their axes.
 *
 * three.js turns each arrow to whichever end of its axis faces the camera, so an arrow can point the
 * opposite way to the sensor's frame line for that axis.
 */
export function keepArrowsOnTheirAxes(controls: unknown) {
  const gizmo = (controls as { gizmo?: Gizmo } | null)?.gizmo;
  if (!gizmo) return;
  const alreadyPatched = patchedGizmos.has(gizmo);
  if (alreadyPatched) return;
  patchedGizmos.add(gizmo);

  const updateMatrixWorld = gizmo.updateMatrixWorld;
  gizmo.updateMatrixWorld = (force?: boolean) => {
    updateMatrixWorld(force);
    if (gizmo.mode !== "translate") return;
    const handles: GizmoHandle[] = [...gizmo.picker.translate.children, ...gizmo.gizmo.translate.children];
    for (const handle of handles) {
      const { scale } = handle;
      // three.js shrinks an axis that points straight at the camera to nothing. Leave that axis hidden.
      const isHidden = Math.abs(scale.x) < HIDDEN_HANDLE_SCALE;
      if (isHidden) continue;
      // Each axis has an arrow for its positive end, "fwd", and one for its negative end, "bwd"
      if (handle.tag === "fwd") handle.visible = true;
      if (handle.tag === "bwd") handle.visible = false;
      scale.set(Math.abs(scale.x), Math.abs(scale.y), Math.abs(scale.z));
      handle.updateMatrixWorld(true);
    }
  };
}
