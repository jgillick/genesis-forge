import { expect, it } from "vitest";
import { testRegistry, testSpec } from "../shared/testSpec";
import { addTrainingGroup, getPolicyGroups, removeUnfilledGroup } from "./observationGroups";

const registry = testRegistry({ ObservationManager: { type: "observation", kinds: [], doc: "", params: {} } });

/** A spec with an observation manager for each group, and these lists of groups for training. */
function specWith(groups: string[], lists?: Record<string, string[]>) {
  const spec = testSpec();
  for (const name of groups) spec.managers.push({ id: name, class: "ObservationManager", args: { name } });
  spec.training = { cfg: lists ? { obs_groups: lists } : {} };
  return spec;
}

it("finds the policy's groups as rsl_rl does", () => {
  expect(getPolicyGroups(specWith(["base"], { actor: ["base"] }), registry)).toEqual(["base"]);
  expect(getPolicyGroups(specWith(["actor"]), registry)).toEqual(["actor"]);
  expect(getPolicyGroups(specWith(["critic"]), registry)).toEqual(["policy"]);
});

it("doesn't list a group twice", () => {
  const spec = specWith(["policy"], { actor: ["policy"], critic: ["policy", "privileged"] });
  addTrainingGroup(spec, registry, "privileged");
  expect(spec.training?.cfg).toEqual({ obs_groups: { actor: ["policy"], critic: ["policy", "privileged"] } });
});

it("gives the critic the policy's observations when its only group is gone", () => {
  const spec = specWith(["policy"], { actor: ["policy"], critic: ["critic"] });
  removeUnfilledGroup(spec, registry, "critic");
  expect(spec.training?.cfg).toEqual({ obs_groups: { actor: ["policy"], critic: ["policy"] } });
});

it("keeps a group that another manager fills, and the policy's only one", () => {
  for (const spec of [
    specWith(["policy", "extra"], { actor: ["policy", "extra"] }),
    specWith([], { actor: ["extra"] }),
  ]) {
    const before = structuredClone(spec);
    removeUnfilledGroup(spec, registry, "extra");
    expect(spec).toEqual(before);
  }
});
