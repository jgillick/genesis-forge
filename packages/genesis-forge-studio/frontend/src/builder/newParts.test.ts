import { expect, it } from "vitest";
import type { Registry } from "../shared/api";
import { testRegistry, testSpec } from "../shared/testSpec";
import { newManager, newSensor } from "./newParts";

const actuatorParam = { required: true, schema: { "x-ref": ["ActuatorManager"] } };
const registry: Registry = {
  ...testRegistry({
    ActuatorManager: { type: "actuator", kinds: ["ActuatorManager"], doc: "", params: {} },
    PositionActionManager: { type: "action", kinds: ["PositionActionManager"], doc: "", params: {} },
    RewardManager: { type: "reward", kinds: ["RewardManager"], doc: "", params: {} },
    PowerMonitor: { type: "monitor", kinds: ["PowerMonitor"], doc: "", params: { actuator_manager: actuatorParam } },
  }),
  sensors: {
    Lidar: { doc: "", params: {}, patterns: ["GridPattern", "SphericalPattern"] },
    Raycaster: { doc: "", params: {}, patterns: ["SphericalPattern", "GridPattern"] },
  },
};

it("fills in a reference that only one manager fits", () => {
  const spec = testSpec();
  const actuators = { $ref: "actuators" };
  expect(newManager("PowerMonitor", spec, registry).args).toEqual({ actuator_manager: actuators });
  spec.managers.push({ id: "arm", class: "ActuatorManager", args: {} });
  expect(newManager("PowerMonitor", spec, registry).args).toEqual({});
});

it("gives a terrain manager the terrain's layout", () => {
  const layout = { required: false, schema: { "x-ref": ["TerrainLayout"] } };
  const terrainRegistry = testRegistry({
    TerrainManager: { type: "terrain", kinds: ["TerrainManager"], doc: "", params: { layout } },
  });
  expect(newManager("TerrainManager", testSpec(), terrainRegistry).args).toEqual({
    layout: { $ref: "terrain_layout" },
  });
});

it("starts a ray-casting sensor with a pattern", () => {
  const lidar = newSensor("Lidar", { link: "base" }, registry);
  expect(lidar.options).toEqual({ pattern: { type: "SphericalPattern" } });
  const raycaster = newSensor("Raycaster", { site: "camera" }, registry);
  expect(raycaster.options?.pattern).toMatchObject({ type: "GridPattern" });
  expect(raycaster).not.toHaveProperty("link");
});
