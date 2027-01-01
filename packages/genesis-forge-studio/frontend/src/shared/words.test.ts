import { expect, it } from "vitest";
import { aboutOf, fileName, humanize, objectsLabel } from "./words";

it("writes an argument's name as a label", () => {
  expect(humanize("max_episode_length_sec")).toBe("Max episode length (s)");
  expect(humanize("decimate_face_num")).toBe("Decimate face count");
  expect(humanize("s")).toBe("S");
});

it("takes the first sentence of a docstring, without its markup", () => {
  expect(aboutOf("Moves the :class:`~a.Robot` up. Then down.\n\nMore.")).toBe("Moves the a.Robot up");
  expect(aboutOf(undefined)).toBe("");
});

it("counts a group of objects", () => {
  expect(objectsLabel({ shape: "Box", count: 30 })).toBe("30 Boxes");
  expect(objectsLabel({ shape: "Sphere" })).toBe("a Sphere");
});

it("takes a file's name from a path on any system", () => {
  expect(fileName("../go2/urdf/go2.urdf")).toBe("go2.urdf");
  expect(fileName("C:\\Users\\dev\\robots")).toBe("robots");
  expect(fileName("C:\\")).toBe("");
});
