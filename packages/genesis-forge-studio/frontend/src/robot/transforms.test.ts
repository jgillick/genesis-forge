import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { RobotLink, RobotSite } from "../shared/api";
import { linkMatrix, sensorMatrix, siteMatrix, siteOffsets, toOffsets } from "./transforms";

const HALF = Math.SQRT1_2;

// A link one metre up, turned 90 degrees to the left, so its x axis points along the world's y
const turnedLink: RobotLink = { name: "base", index: 0, parent: -1, pos: [0, 0, 1], quat: [HALF, 0, 0, HALF] };
const site: RobotSite = { name: "imu", link: "base", pos: [0.1, 0, 0], quat: [1, 0, 0, 0], problem: null };

function expectPoint(point: THREE.Vector3, expected: [number, number, number]) {
  point.toArray().forEach((coordinate, axis) => expect(coordinate).toBeCloseTo(expected[axis], 6));
}

const positionOf = (matrix: THREE.Matrix4) => new THREE.Vector3().setFromMatrixPosition(matrix);

describe("where things are in the world", () => {
  it("reads a link's quaternion as w, x, y, z", () => {
    const point = new THREE.Vector3(1, 0, 0).applyMatrix4(linkMatrix(turnedLink));
    expectPoint(point, [0, 1, 1]);
  });

  it("puts a sensor at its offset in the link's frame", () => {
    const matrix = sensorMatrix(turnedLink, { type: "IMU", pos_offset: [0.2, 0, 0] });
    expectPoint(positionOf(matrix), [0, 0.2, 1]);
  });

  it("puts a sensor without offsets at its link", () => {
    const matrix = sensorMatrix(turnedLink, { type: "IMU" });
    expectPoint(positionOf(matrix), [0, 0, 1]);
  });

  it("turns a sensor by roll, then pitch, then yaw", () => {
    const link: RobotLink = { ...turnedLink, pos: [0, 0, 0], quat: [1, 0, 0, 0] };
    const matrix = sensorMatrix(link, { type: "IMU", euler_offset: [90, 0, 90] });
    // Roll takes y to z, and yaw leaves z alone
    expectPoint(new THREE.Vector3(0, 1, 0).applyMatrix4(matrix), [0, 0, 1]);
  });

  it("puts a site in its link's frame", () => {
    const matrix = siteMatrix(new Map([["base", turnedLink]]), site);
    expectPoint(positionOf(matrix!), [0, 0.1, 1]);
  });

  it("has no place for a site whose link is missing", () => {
    expect(siteMatrix(new Map(), site)).toBeNull();
    expect(siteMatrix(new Map([["base", turnedLink]]), { ...site, link: null })).toBeNull();
  });
});

describe("offsets", () => {
  it("gives back the offsets a sensor was placed with", () => {
    const link: RobotLink = { ...turnedLink, pos: [0, 0, 0], quat: [1, 0, 0, 0] };
    const offsets = { pos_offset: [0.1, -0.2, 0.3], euler_offset: [10, 20, 30] };
    const matrix = sensorMatrix(link, { type: "IMU", ...offsets });
    const position = new THREE.Vector3();
    const quaternion = new THREE.Quaternion();
    matrix.decompose(position, quaternion, new THREE.Vector3());
    expect(toOffsets(position.toArray(), quaternion)).toEqual(offsets);
  });

  it("rounds, and writes 0 in place of -0", () => {
    const { pos_offset } = toOffsets([0.123456, -0.00001, 0], new THREE.Quaternion());
    expect(pos_offset).toEqual([0.1235, 0, 0]);
  });

  it("gives a site's rotation in degrees", () => {
    expect(siteOffsets({ ...site, quat: [HALF, 0, 0, HALF] })).toEqual({
      pos_offset: [0.1, 0, 0],
      euler_offset: [0, 0, 90],
    });
  });
});
