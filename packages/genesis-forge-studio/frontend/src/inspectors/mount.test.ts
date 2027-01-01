import { describe, expect, it } from "vitest";
import type { RobotLink, RobotSite, SensorData } from "../shared/api";
import { changeMount, mountValue } from "./mount";

const base: RobotLink = { name: "base", index: 0, parent: -1, pos: [0, 0, 0], quat: [1, 0, 0, 0] };
const foot: RobotLink = { ...base, name: "foot", index: 1, parent: 0 };
const links = [base, foot];
const site: RobotSite = { name: "chest", link: "base", pos: [0.1, 0, 0.2], quat: [1, 0, 0, 0], problem: null };

describe("mountValue", () => {
  it("names the site, the link, or neither", () => {
    expect(mountValue({ type: "IMU", site: "chest" })).toBe("site:chest");
    expect(mountValue({ type: "IMU", link: "base" })).toBe("link:base");
    expect(mountValue({ type: "IMU" })).toBe("");
  });
});

describe("changeMount", () => {
  it("drops the link and the offsets when a sensor goes on a site", () => {
    const sensor: SensorData = { type: "IMU", link: "base", pos_offset: [1, 0, 0], euler_offset: [0, 0, 90] };
    changeMount(sensor, "site:chest", undefined, links);
    expect(sensor).toEqual({ type: "IMU", site: "chest" });
  });

  it("keeps the sensor where it was when it moves from a site to the site's link", () => {
    const sensor: SensorData = { type: "IMU", site: "chest" };
    changeMount(sensor, "link:base", site, links);
    expect(sensor).toEqual({ type: "IMU", link: "base", pos_offset: [0.1, 0, 0.2], euler_offset: [0, 0, 0] });
  });

  it("puts the sensor at the link when it moves from a site to another link", () => {
    const sensor: SensorData = { type: "IMU", site: "chest" };
    changeMount(sensor, "link:foot", site, links);
    expect(sensor).toEqual({ type: "IMU", link: "foot", pos_offset: [0, 0, 0], euler_offset: [0, 0, 0] });
  });

  it("keeps the offsets between two links", () => {
    const sensor: SensorData = { type: "IMU", link: "base", pos_offset: [1, 0, 0] };
    changeMount(sensor, "link:foot", undefined, links);
    expect(sensor).toEqual({ type: "IMU", link: "foot", pos_offset: [1, 0, 0] });
  });

  it("keeps a colon that's in a link's name", () => {
    const sensor: SensorData = { type: "IMU" };
    changeMount(sensor, "link:robot:base", undefined, links);
    expect(sensor.link).toBe("robot:base");
  });
});
