// The lines and dots that show a sensor's rays
import * as THREE from "three";
import type { Rays } from "../shared/api";

// The longest a ray is drawn, in metres, so a 20 m lidar doesn't dwarf the robot. A dot still shows
// where a longer ray meets the ground.
const MAX_RAY_LENGTH = 1.0;
// A ray whose downward slope is smaller than this counts as level, and never meets the ground
const LEVEL_SLOPE = 1e-6;
const COORDINATES_PER_POINT = 3;
const POINTS_PER_LINE = 2;

/** A line for each ray, and a dot for each ray that meets the ground. */
export interface RayGeometry {
  lines: THREE.BufferGeometry;
  hits: THREE.BufferGeometry;
}

/** An empty geometry with room for some points. */
function pointsGeometry(pointCount: number): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  const coordinates = new Float32Array(pointCount * COORDINATES_PER_POINT);
  geometry.setAttribute("position", new THREE.BufferAttribute(coordinates, COORDINATES_PER_POINT));
  return geometry;
}

/** Empty geometry with room for the lines and dots of this many rays. */
export function newRayGeometry(rayCount: number): RayGeometry {
  return { lines: pointsGeometry(rayCount * POINTS_PER_LINE), hits: pointsGeometry(rayCount) };
}

/** Work out where each ray ends and meets the ground, for a sensor placed at `toWorld`. */
export function drawRays(
  rays: Rays,
  geometry: RayGeometry,
  toWorld: THREE.Matrix4,
  minRange: number,
  maxRange: number,
) {
  const linePoints = geometry.lines.getAttribute("position") as THREE.BufferAttribute;
  const hitPoints = geometry.hits.getAttribute("position") as THREE.BufferAttribute;
  const start = new THREE.Vector3();
  const direction = new THREE.Vector3();
  const end = new THREE.Vector3();
  const ground = new THREE.Vector3();
  const worldStart = new THREE.Vector3();
  const worldDirection = new THREE.Vector3();
  let hitCount = 0;

  rays.starts.forEach((rayStart, index) => {
    start.fromArray(rayStart);
    direction.fromArray(rays.dirs[index]).normalize();
    worldStart.copy(start).applyMatrix4(toWorld);
    worldDirection.copy(direction).transformDirection(toWorld);

    // The ground is z = 0, where the view draws it. Only a ray that points down meets the ground.
    const pointsDown = worldDirection.z < -LEVEL_SLOPE;
    const distanceToGround = pointsDown ? -worldStart.z / worldDirection.z : Infinity;
    const meetsGround = distanceToGround >= minRange && distanceToGround <= maxRange;

    const rayLength = meetsGround ? distanceToGround : maxRange;
    end.copy(start).addScaledVector(direction, Math.min(rayLength, MAX_RAY_LENGTH));
    const firstPoint = index * POINTS_PER_LINE;
    linePoints.setXYZ(firstPoint, start.x, start.y, start.z);
    linePoints.setXYZ(firstPoint + 1, end.x, end.y, end.z);

    if (meetsGround) {
      ground.copy(start).addScaledVector(direction, distanceToGround);
      hitPoints.setXYZ(hitCount, ground.x, ground.y, ground.z);
      hitCount += 1;
    }
  });

  linePoints.needsUpdate = true;
  hitPoints.needsUpdate = true;
  geometry.hits.setDrawRange(0, hitCount);
  geometry.lines.computeBoundingSphere();
  geometry.hits.computeBoundingSphere();
}
