import { expect, it } from "vitest";
import { searchNames } from "./nameOptions";

const JOINTS = ["FL_hip", "FR_hip", "FL_knee", "FR_knee"];
const patternsFor = (query: string, taken: string[] = [], covered: string[] = []) =>
  searchNames("joint", JOINTS, taken, covered, query).map((option) => option.pattern);

it("suggests every name, then groups, then each name", () => {
  expect(patternsFor("")).toEqual([".*", ".*_hip", ".*_knee", "FL_.*", "FR_.*", ...JOINTS]);
});

it("leaves out what the field already has", () => {
  const patterns = patternsFor("", [".*_hip"], ["FL_hip", "FR_hip"]);
  expect(patterns).toEqual([".*", ".*_knee", "FL_.*", "FR_.*", "FL_knee", "FR_knee"]);
});

it("offers the typed text last, with how many names it matches", () => {
  const options = searchNames("joint", JOINTS, [], [], "FL_k.*");
  expect(options).toEqual([{ pattern: "FL_k.*", label: "FL_k.*", note: "1", typed: true }]);
  // It's already a suggestion
  expect(patternsFor("FL_hip")).toEqual(["FL_hip"]);
});
