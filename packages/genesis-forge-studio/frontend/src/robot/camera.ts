// How the 3D view's camera frames things
import type { MutableRefObject } from "react";
import * as THREE from "three";
import { RADIANS_PER_DEGREE } from "./transforms";

// Vertical field of view in degrees, when the view isn't looking through the spec's camera
export const VIEW_FOV = 40;
// The side the view looks at things from
const VIEW_DIRECTION = new THREE.Vector3(1, -1.2, 0.8).normalize();

/** The shape of a camera's picture, as width over height, and its vertical field of view in degrees. */
export interface Framing {
  aspect: number;
  fov: number;
}

/**
 * True once something other than the robot has aimed the view's camera: an object that was
 * picked, or the spec's camera. A robot that finishes loading after that leaves the view alone.
 */
export type CameraPlaced = MutableRefObject<boolean>;

/** The parts of drei's OrbitControls used here. Fiber's own type for `controls` leaves them out. */
export interface ViewControls extends THREE.EventDispatcher<{ start: object }> {
  /** The point the camera looks at and turns around */
  target: THREE.Vector3;
  update: () => void;
}

/**
 * Move the camera to show a whole box, from the view's usual side. The camera stands
 * `distanceFactor` times the box's diagonal away.
 */
export function frameBox(box: THREE.Box3, camera: THREE.Camera, controls: ViewControls, distanceFactor: number) {
  const center = box.getCenter(new THREE.Vector3());
  const diagonal = box.getSize(new THREE.Vector3()).length();
  controls.target.copy(center);
  camera.position.copy(center).addScaledVector(VIEW_DIRECTION, diagonal * distanceFactor);
  controls.update();
}

/** The vertical field of view, in degrees, that shows a camera's whole picture in a view of this aspect ratio. */
export function fovToShow(framing: Framing, viewAspect: number): number {
  const widening = Math.max(1, framing.aspect / viewAspect);
  const halfAngle = (framing.fov / 2) * RADIANS_PER_DEGREE;
  const widenedHalfAngle = Math.atan(Math.tan(halfAngle) * widening);
  return (2 * widenedHalfAngle) / RADIANS_PER_DEGREE;
}
