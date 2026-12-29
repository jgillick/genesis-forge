import { expect, it } from "vitest";
import { testRegistry, testSpec } from "../shared/testSpec";
import { pageSelection } from "./pageSelection";

it("opens the terrain's page for a terrain manager", () => {
  const registry = testRegistry({
    TerrainManager: { type: "terrain", kinds: ["TerrainManager"], doc: "", params: {} },
    RewardManager: { type: "reward", kinds: ["RewardManager"], doc: "", params: {} },
  });
  const spec = testSpec();
  spec.managers.push({ id: "ground", class: "TerrainManager", args: {} });
  expect(pageSelection({ kind: "manager", id: "ground" }, spec, registry)).toEqual({ kind: "scene", part: "terrain" });
  const rewards = { kind: "manager", id: "rewards" } as const;
  expect(pageSelection(rewards, spec, registry)).toBe(rewards);
});
