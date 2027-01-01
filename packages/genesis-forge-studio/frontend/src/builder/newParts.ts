// What the parts you add to a spec start with: sensors, groups of objects and managers
import type { ManagerData, ObjectShape, Registry, SensorData, SpecData } from "../shared/api";
import { newManagerId } from "../shared/names";
import { fitsRef, refTargets } from "../shared/refs";
import type { Mount } from "./selection";

// The pattern a new ray-casting sensor starts with. A lidar sweeps all around.
// Other sensors look down in a grid, like a height scan, if they support one.
const FIRST_PATTERN: Record<string, string> = { Lidar: "SphericalPattern" };
const FALLBACK_PATTERN = "GridPattern";
// The arguments a new sensor's pattern starts with: a 1 m square of rays, 0.1 m apart, straight down
const FIRST_PATTERN_ARGS: Record<string, Record<string, unknown>> = {
  GridPattern: { resolution: 0.1, size: [1.0, 1.0], direction: [0, 0, -1] },
};

/** What a new group of objects is called, by its shape. */
export const OBJECT_GROUP_NAMES: Record<ObjectShape, string> = {
  Box: "boxes",
  Sphere: "spheres",
  Cylinder: "cylinders",
};

/** A new sensor of a type. A ray-casting sensor gets a pattern to start with. */
export function newSensor(type: string, mount: Mount, registry: Registry | null): SensorData {
  // On a link, a sensor has offsets of its own. A site already has a link and offsets.
  const sensor: SensorData =
    "site" in mount
      ? { type, site: mount.site }
      : { type, link: mount.link, pos_offset: [0, 0, 0], euler_offset: [0, 0, 0] };
  const patterns = registry?.sensors?.[type]?.patterns ?? [];
  if (patterns.length) {
    const preferred = [FIRST_PATTERN[type], FALLBACK_PATTERN];
    const pattern = preferred.find((name) => patterns.includes(name)) ?? patterns[0];
    sensor.options = { pattern: { type: pattern, ...FIRST_PATTERN_ARGS[pattern] } };
  }
  return sensor;
}

/**
 * A new manager of a class. Each required reference that only one thing fits is filled in, like the
 * actuators for a PowerMonitor, so the manager doesn't start with a problem.
 */
export function newManager(className: string, spec: SpecData, registry: Registry | null): ManagerData {
  const takenIds = spec.managers.map((manager) => manager.id);
  // Leave out the ground, which fits wherever the robot does but is rarely what's meant
  const targets = refTargets(spec, registry).filter((target) => target.id !== "terrain");
  const args: Record<string, unknown> = {};
  for (const [name, param] of Object.entries(registry?.managers[className]?.params ?? {})) {
    const allowed = param.schema["x-ref"];
    const fitting = allowed ? targets.filter((target) => fitsRef(target, allowed)) : [];
    if (param.required && fitting.length === 1) args[name] = { $ref: fitting[0].id };
  }
  // Its layout is optional, but it's what gives each subterrain its name and level
  const takesLayout =
    registry?.managers[className]?.type === "terrain" && "layout" in registry.managers[className].params;
  if (takesLayout) args.layout = { $ref: "terrain_layout" };
  return { id: newManagerId(className, takenIds), class: className, args };
}
