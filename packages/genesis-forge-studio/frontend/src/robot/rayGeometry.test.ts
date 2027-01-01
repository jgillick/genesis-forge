import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { Rays } from "../shared/api";
import { drawRays, newRayGeometry } from "./rayGeometry";

const DOWN: Rays = { starts: [[0, 0, 0]], dirs: [[0, 0, -1]] };
const atHeight = (metres: number) => new THREE.Matrix4().makeTranslation(0, 0, metres);

/** Draw some rays, and return where the lines end and the dots are, in the sensor's frame. */
function draw(rays: Rays, toWorld: THREE.Matrix4, minRange = 0, maxRange = 20) {
  const geometry = newRayGeometry(rays.starts.length);
  drawRays(rays, geometry, toWorld, minRange, maxRange);
  const linePoints = geometry.lines.getAttribute("position");
  const hitPoints = geometry.hits.getAttribute("position");
  const pointAt = (points: typeof linePoints, index: number) =>
    new THREE.Vector3().fromBufferAttribute(points, index).toArray();
  return {
    ends: rays.starts.map((_, index) => pointAt(linePoints, index * 2 + 1)),
    hits: Array.from({ length: geometry.hits.drawRange.count }, (_, index) => pointAt(hitPoints, index)),
  };
}

describe("drawRays", () => {
  it("ends a ray where it meets the ground, with a dot there", () => {
    const { ends, hits } = draw(DOWN, atHeight(0.5));
    expect(ends).toEqual([[0, 0, -0.5]]);
    expect(hits).toEqual([[0, 0, -0.5]]);
  });

  it("draws at most a metre of a longer ray, and still puts a dot on the ground", () => {
    const { ends, hits } = draw(DOWN, atHeight(3));
    expect(ends).toEqual([[0, 0, -1]]);
    expect(hits).toEqual([[0, 0, -3]]);
  });

  it("has no dot for ground that's outside the sensor's range", () => {
    expect(draw(DOWN, atHeight(3), 0, 2).hits).toEqual([]);
    expect(draw(DOWN, atHeight(0.5), 1, 20).hits).toEqual([]);
  });

  it("has no dot for a ray that's level or points up", () => {
    const rays: Rays = {
      starts: [
        [0, 0, 0],
        [0, 0, 0],
      ],
      dirs: [
        [1, 0, 0],
        [0, 0, 1],
      ],
    };
    expect(draw(rays, atHeight(0.5)).hits).toEqual([]);
  });

  it("puts the dots of the rays that meet the ground first", () => {
    const rays: Rays = {
      starts: [
        [0, 0, 0],
        [0.25, 0, 0],
      ],
      dirs: [
        [0, 0, 1],
        [0, 0, -1],
      ],
    };
    expect(draw(rays, atHeight(0.5)).hits).toEqual([[0.25, 0, -0.5]]);
  });

  it("finds the ground from a sensor that's turned", () => {
    // Turned 90 degrees about y, so the sensor's x axis points at the ground
    const toWorld = atHeight(0.5).multiply(new THREE.Matrix4().makeRotationY(Math.PI / 2));
    const { hits } = draw({ starts: [[0, 0, 0]], dirs: [[2, 0, 0]] }, toWorld);
    expect(hits).toHaveLength(1);
    expect(hits[0][0]).toBeCloseTo(0.5, 6);
  });
});
