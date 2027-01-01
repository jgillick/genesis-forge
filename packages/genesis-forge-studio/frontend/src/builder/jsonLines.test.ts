import { expect, it } from "vitest";
import { testSpec } from "../shared/testSpec";
import { formatJson, pathOf, standaloneJson } from "./jsonLines";

it("writes the same text as JSON.stringify", () => {
  const spec = { ...testSpec(), empty: { list: [], dict: {} }, unset: undefined };
  expect(formatJson(spec, null).lines.join("\n")).toBe(JSON.stringify(spec, null, 2));
});

it("finds the lines of the selected item", () => {
  const spec = testSpec();
  const path = pathOf({ kind: "manager", id: "rewards", item: "height" }, spec);
  const { lines, range } = formatJson(spec, path);
  const part = standaloneJson(lines.slice(range?.first, (range?.last ?? 0) + 1));
  expect(JSON.parse(part)).toEqual({ weight: -1, fn: { $fn: "rewards.base_height" } });
});
