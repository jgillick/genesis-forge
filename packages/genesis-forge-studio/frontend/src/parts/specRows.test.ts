import { describe, expect, it } from "vitest";
import type { Registry, Schema, SpecData } from "../shared/api";
import { testRegistry, testSpec } from "../shared/testSpec";
import { missingParts } from "./missingParts";
import { searchSpec } from "./searchSpec";
import { partOf, rowKeyOf, specRows } from "./specRows";

const itemsOf = (kind: string) => ({
  required: false,
  schema: {
    type: "object",
    additionalProperties: { type: "object", properties: { fn: { "x-fn": kind } } },
  } satisfies Schema,
});
const manager = (type: string, params = {}) => ({ type, kinds: [], doc: "", params });
const registry: Registry = {
  ...testRegistry({
    ActuatorManager: { ...manager("actuator"), kinds: ["ActuatorManager"] },
    PositionActionManager: manager("action"),
    RewardManager: manager("reward", { cfg: itemsOf("reward") }),
    ObservationManager: manager("observation", { cfg: itemsOf("observation") }),
    TerrainManager: manager("terrain"),
    EventManager: manager("event", { on_reset: itemsOf("event"), cfg: { ...itemsOf("event"), deprecated: true } }),
    MyManager: { ...manager("thing"), doc: "Does a thing. And more." },
  }),
  functions: {
    "rewards.base_height": {
      category: "reward",
      doc: "Penalize being far from a height.",
      params: { target_height: { required: false, schema: { type: "number" }, default: 0.3 } },
    } as unknown as Registry["functions"][string],
    "mine.spin": {
      category: "reward",
      doc: "Spinning round. Tags: x",
      params: {},
    } as unknown as Registry["functions"][string],
  },
};

function rowsOf(spec: SpecData) {
  return specRows(spec, registry);
}
const rowNamed = (spec: SpecData, name: string) => rowsOf(spec).find((row) => row.name === name);

/** A spec with an observation manager for each of these groups. */
function withObservations(...groups: string[]): SpecData {
  const spec = testSpec();
  for (const name of groups) {
    const cfg = { [`${name}_speed`]: { fn: { $fn: "observations.entity_linear_velocity" } } };
    spec.managers.push({ id: name, class: "ObservationManager", args: { name, cfg } });
  }
  return spec;
}

describe("the rows", () => {
  it("names each item and says what it does", () => {
    const spec = testSpec();
    spec.managers[2].args.cfg = {
      height: { weight: -1, fn: { $fn: "rewards.base_height" } },
      up: { weight: 0.5, fn: { $fn: "rewards.is_alive" }, when: { $ref: "walk_command.when_stopped" } },
      spin: { weight: 2, fn: { $fn: "mine.spin" } },
    };
    expect(rowNamed(spec, "height")).toMatchObject({ section: "rewards", detail: { text: "-1", tone: "bad" } });
    expect(rowNamed(spec, "up")).toMatchObject({
      section: "rewards",
      about: "rewards.is_alive",
      detail: { text: "+0.5", tone: "good" },
    });
    expect(rowNamed(spec, "spin")?.about).toBe("Spinning round");
  });

  it("sets apart the observations the policy doesn't see", () => {
    const spec = withObservations("policy", "privileged");
    expect(rowNamed(spec, "policy_speed")?.section).toBe("observations");
    expect(rowNamed(spec, "privileged_speed")?.section).toBe("privileged");
    // Each group's manager is with its observations
    expect(rowNamed(spec, "policy")).toMatchObject({ section: "observations", isList: true });
    expect(rowNamed(spec, "privileged")).toMatchObject({ section: "privileged", isList: true });
    spec.training = { cfg: { obs_groups: { actor: ["policy", "privileged"] } } };
    expect(rowNamed(spec, "privileged_speed")?.section).toBe("observations");
  });

  it("sums up the settings of a manager with a list", () => {
    const spec = withObservations("policy", "privileged");
    Object.assign(spec.managers[4].args, { history_len: 3, noise: 0.1 });
    expect(rowNamed(spec, "policy")?.detail?.text).toBe("no history · no noise");
    expect(rowNamed(spec, "privileged")?.detail?.text).toBe("history of 3 steps · noise of 0.1");
  });

  it("lists events under the old cfg argument as interval events", () => {
    const spec = testSpec();
    const shove = { interval_range_s: [3, 8], fn: { $fn: "events.push_force" } };
    spec.managers.push({ id: "events", class: "EventManager", args: { cfg: { shove } } });
    expect(rowNamed(spec, "shove")).toMatchObject({ section: "on_interval", detail: { text: "every 3 to 8 s" } });
  });

  it("has a place for a manager of an unknown type", () => {
    const spec = testSpec();
    spec.managers.push({ id: "thing", class: "MyManager", args: {} });
    expect(rowNamed(spec, "thing")).toMatchObject({ section: "code", about: "Does a thing" });
  });
});

describe("what a selection opens", () => {
  it("opens a joint in its manager's row, and a terrain manager in the terrain's", () => {
    const spec = testSpec();
    spec.managers.push({ id: "ground", class: "TerrainManager", args: {} });
    const joint = { kind: "manager", id: "actuators", item: "left_hip" } as const;
    expect(rowKeyOf(joint, spec, registry)).toBe("manager:actuators");
    expect(rowKeyOf({ kind: "manager", id: "ground" }, spec, registry)).toBe("scene:terrain");
  });

  it("stays in the part when what was open is removed", () => {
    const spec = testSpec();
    const rows = rowsOf(spec);
    expect(partOf({ kind: "manager", id: "rewards", item: "gone" }, rows, spec, registry)).toBe("rewards");
    expect(partOf({ kind: "sensor", name: "gone" }, rows, spec, registry)).toBe("sensors");
    expect(partOf({ kind: "manager", id: "gone" }, rows, spec, registry)).toBeNull();
  });
});

describe("what's missing", () => {
  const missingIn = (spec: SpecData) => missingParts(rowsOf(spec), registry).map(({ part }) => part);

  it("counts a manager with an empty list as missing", () => {
    const spec = withObservations("policy");
    expect(missingIn(spec)).toEqual([]);
    spec.managers[2].args.cfg = {};
    expect(missingIn(spec)).toEqual(["rewards"]);
  });

  it("needs observations that the policy sees, not only ones for training", () => {
    expect(missingIn(withObservations("privileged"))).toEqual(["observations"]);
  });

  it("can't tell before the catalog has loaded", () => {
    expect(missingParts(specRows(testSpec(), null), null)).toEqual([]);
  });
});

describe("the search", () => {
  const search = (query: string) => {
    const spec = testSpec();
    return searchSpec(query, rowsOf(spec), spec, registry);
  };

  it("finds a row by its docstring, its name or its function", () => {
    for (const query of ["far from", "height", "rewards.base_height"]) {
      expect(search(query)[0]).toMatchObject({ key: "manager:rewards/height", place: "Rewards" });
    }
  });

  it("finds a setting that isn't set, by its name or default", () => {
    const setting = "managers[2] (rewards).cfg.height.fn.args.target_height";
    expect(search("target height")).toMatchObject([{ label: "Target height: 0.3", setting }]);
  });

  it("shows the wandb project that's kept in the runner's config", () => {
    const spec = { ...testSpec(), training: { cfg: { logger: "wandb", wandb_project: "puck" } } };
    expect(searchSpec("wandb project", rowsOf(spec), spec, registry)[0].label).toMatch(/: puck$/);
  });

  it("finds a sensor's place, an object's colors, and the runner's own settings", () => {
    const spec = { ...testSpec(), training: { cfg: { num_steps_per_env: 24 } } };
    const labelsFor = (query: string) => searchSpec(query, rowsOf(spec), spec, registry).map(({ label }) => label);
    expect(labelsFor("euler offset")).toEqual(["Euler offset: not set"]);
    expect(labelsFor("colors")).toEqual(["Colors: not set"]);
    expect(labelsFor("num_steps_per_env")).toEqual([expect.stringMatching(/: 24$/)]);
  });

  it("leaves out the camera's settings while it's off", () => {
    const spec = testSpec();
    expect(searchSpec("lookat", rowsOf(spec), spec, registry)).toHaveLength(1);
    spec.scene.camera = null;
    expect(searchSpec("lookat", rowsOf(spec), spec, registry)).toEqual([]);
  });

  it("finds nothing for nothing", () => {
    expect(search(" ")).toEqual([]);
    expect(search("zebra")).toEqual([]);
  });
});
