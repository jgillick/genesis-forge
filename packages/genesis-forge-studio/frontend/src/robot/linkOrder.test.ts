import { expect, it } from "vitest";
import type { RobotLink } from "../shared/api";
import { linksInTreeOrder } from "./linkOrder";

const link = (name: string, index: number, parent: number): RobotLink => ({
  name,
  index,
  parent,
  pos: [0, 0, 0],
  quat: [1, 0, 0, 0],
});

it("lists each link's children right after it, one level deeper", () => {
  const links = [link("base", 0, -1), link("left_hip", 1, 0), link("right_hip", 2, 0), link("left_foot", 3, 1)];
  const listed = linksInTreeOrder(links).map(({ link: { name }, depth }) => [name, depth]);
  expect(listed).toEqual([
    ["base", 0],
    ["left_hip", 1],
    ["left_foot", 2],
    ["right_hip", 1],
  ]);
});
