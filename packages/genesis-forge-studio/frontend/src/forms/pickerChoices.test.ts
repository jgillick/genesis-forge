import { expect, it } from "vitest";
import { type Choice, searchChoices, tagsByUse } from "./pickerChoices";

const choice = (name: string, tags: string[], about: string): Choice => ({
  name,
  short: name,
  group: "",
  about,
  tags,
  text: `${name} ${tags.join(" ")} ${about}`.toLowerCase(),
});
const CHOICES = [
  choice("orientation", ["posture"], "Penalises tilt, like a low height on one side"),
  choice("base_height", ["posture"], "Keeps the base up"),
  choice("air_time", ["gait"], "Rewards long steps"),
];

it("needs every word to match, and puts matches in the name first", () => {
  const namesFor = (query: string) => searchChoices(CHOICES, query).map((found) => found.name);
  expect(namesFor("height")).toEqual(["base_height", "orientation"]);
  expect(namesFor("Posture tilt")).toEqual(["orientation"]);
  expect(namesFor("  ")).toHaveLength(3);
});

it("lists the most used tags first", () => {
  expect(tagsByUse([...CHOICES].reverse())).toEqual(["posture", "gait"]);
});
