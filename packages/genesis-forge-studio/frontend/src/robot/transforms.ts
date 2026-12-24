// Where links, sensors and sites are, as three.js matrices, and back to the offsets a spec keeps
import * as THREE from "three";
import type { RobotLink, RobotSite, SensorData } from "../shared/api";

export const RADIANS_PER_DEGREE = Math.PI / 180;
// Genesis turns a sensor's euler_offset into a rotation as roll, then pitch, then yaw
const EULER_ORDER = "ZYX";
// Decimal places a dragged sensor's offsets keep: metres to a tenth of a millimetre, and degrees
const OFFSET_PLACES = 4;
const ANGLE_PLACES = 2;

/** A pose as a matrix, from a position and Genesis's w, x, y, z quaternion. */
function poseMatrix(pos: [number, number, number], quat: [number, number, number, number]): THREE.Matrix4 {
  const [w, x, y, z] = quat;
  return new THREE.Matrix4().compose(
    new THREE.Vector3(...pos),
    new THREE.Quaternion(x, y, z, w),
    new THREE.Vector3(1, 1, 1),
  );
}

/** Where a link is in the world. */
export const linkMatrix = (link: RobotLink) => poseMatrix(link.pos, link.quat);

/** Where a sensor is in the world, at its offset from its link. */
export function sensorMatrix(link: RobotLink, sensor: SensorData): THREE.Matrix4 {
  const [x, y, z] = sensor.pos_offset ?? [0, 0, 0];
  const [roll, pitch, yaw] = sensor.euler_offset ?? [0, 0, 0];
  const euler = new THREE.Euler(
    roll * RADIANS_PER_DEGREE,
    pitch * RADIANS_PER_DEGREE,
    yaw * RADIANS_PER_DEGREE,
    EULER_ORDER,
  );
  const offset = new THREE.Matrix4().compose(
    new THREE.Vector3(x, y, z),
    new THREE.Quaternion().setFromEuler(euler),
    new THREE.Vector3(1, 1, 1),
  );
  return linkMatrix(link).multiply(offset);
}

/** Where a site is in the world, or null if the robot doesn't have the site's link. */
export function siteMatrix(links: Map<string, RobotLink>, site: RobotSite): THREE.Matrix4 | null {
  const link = links.get(site.link ?? "");
  if (!link) return null;
  return linkMatrix(link).multiply(poseMatrix(site.pos, site.quat));
}

/** A number rounded to some decimal places, with 0 in place of -0. */
function round(value: number, places: number): number {
  const rounded = Number(value.toFixed(places));
  return rounded === 0 ? 0 : rounded;
}

/** A position and a rotation as a sensor's offsets: metres, and roll, pitch and yaw in degrees. */
export function toOffsets(
  pos: number[],
  quaternion: THREE.Quaternion,
): { pos_offset: number[]; euler_offset: number[] } {
  const euler = new THREE.Euler().setFromQuaternion(quaternion, EULER_ORDER);
  const angles = [euler.x, euler.y, euler.z];
  return {
    pos_offset: pos.map((metres) => round(metres, OFFSET_PLACES)),
    euler_offset: angles.map((radians) => round(radians / RADIANS_PER_DEGREE, ANGLE_PLACES)),
  };
}

/** A site's pose on its link as a sensor's offsets. */
export function siteOffsets(site: RobotSite): { pos_offset: number[]; euler_offset: number[] } {
  const [w, x, y, z] = site.quat;
  return toOffsets(site.pos, new THREE.Quaternion(x, y, z, w));
}
