// Where the scene's objects start
import type { CompleteObject } from "../shared/api";

// How far ahead of the robot an object without a position starts, and the gap between two objects
// in a row, in metres. Matches DEFAULT_OBJECT_X_M and OBJECT_GAP_M in genesis_forge/spec/schema.py.
const DEFAULT_OBJECT_X = 1;
const OBJECT_GAP = 0.4;

/** The z that rests an object on the ground. */
function restingHeight(object: CompleteObject): number {
  const { size, radius, height } = object;
  if (object.shape === "Box") return size[2] / 2;
  if (object.shape === "Cylinder") return height / 2;
  return radius;
}

/** Where each object of a group starts, before an event moves it. Matches the server's ObjectSpec.start. */
export function objectStarts(object: CompleteObject): [number, number, number][] {
  const { size, radius } = object;
  const [x, y, z] = object.pos ?? [DEFAULT_OBJECT_X, 0, restingHeight(object)];
  const footprint = object.shape === "Box" ? size[0] : 2 * radius;
  const spacing = footprint + OBJECT_GAP;
  const count = Math.max(1, object.count);
  return Array.from({ length: count }, (_, index) => [x + index * spacing, y, z]);
}
