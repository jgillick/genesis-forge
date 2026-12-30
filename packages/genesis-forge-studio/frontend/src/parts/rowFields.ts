// The settings in each row, to search
import { managerPath, managerType } from "../shared/managers";
import { shownParams } from "../forms/paramVisibility";
import { paramsInSpec } from "../forms/paramsInSpec";
import { splitItem } from "../forms/itemSettings";
import { configParams } from "../inspectors/configParams";
import { paramsFor } from "../inspectors/objectParams";
import { CAMERA_PARAMS, ENV_PARAMS, ROBOT_PARAMS, TRAINING_PARAMS, withDefaults } from "../inspectors/sceneParams";
import { layoutOfTerrain, paramsFromLayout } from "../inspectors/terrain";
import { wandbProject } from "../inspectors/wandbConfig";
import type { ScenePart } from "../builder/selection";
import { itemGroupOf, itemGroupsOf, itemsIn } from "../pages/items";
import type { ParamInfo, Registry, SpecData } from "../shared/api";
import { filterKeys, isPlainObject } from "../shared/json";
import type { SpecRow } from "./specRows";

export interface RowField {
  name: string;
  /** Its value, or its default if the spec doesn't set it */
  value: unknown;
  /** The path of its field in the forms */
  path: string;
}

function fieldsOf(params: Record<string, ParamInfo>, args: unknown, path: string): RowField[] {
  const set = isPlainObject(args) ? args : {};
  return shownParams(params, set).map((name) => ({
    name,
    value: name in set ? set[name] : params[name].default,
    path: `${path}.${name}`,
  }));
}

function sceneFields(part: ScenePart, spec: SpecData, registry: Registry | null): RowField[] {
  const { scene } = spec;
  const cfg = isPlainObject(spec.training?.cfg) ? spec.training.cfg : {};
  const configFields = (key: string) => {
    const config = isPlainObject(cfg[key]) ? cfg[key] : {};
    return fieldsOf(configParams(config), config, `training.cfg.${key}`);
  };
  switch (part) {
    case "robot":
      return [
        ...fieldsOf(withDefaults(ROBOT_PARAMS, registry?.defaults.robot), scene.robot, "scene.robot"),
        ...fieldsOf(registry?.morphs?.[scene.robot.morph]?.params ?? {}, scene.robot.options, "scene.robot.options"),
      ];
    case "terrain": {
      const { options = {} } = layoutOfTerrain(scene);
      // The form leaves out a surface that isn't set, because JSON can't hold one
      const params = filterKeys(
        registry?.terrain_layout?.params ?? {},
        (name) => name !== "surface" || name in options,
      );
      // The terrain's managers have their settings here too
      const managers = spec.managers.filter((manager) => managerType(registry, manager) === "terrain");
      return [
        ...fieldsOf(params, options, "scene.terrain.options"),
        ...managers.flatMap(({ id }) => managerFields(id, undefined, spec, registry)),
      ];
    }
    case "camera":
      // Its settings are only shown while it's on
      if (scene.camera === null) return [];
      return fieldsOf(withDefaults(CAMERA_PARAMS, registry?.defaults.camera), scene.camera, "scene.camera");
    case "env":
      return fieldsOf(withDefaults(ENV_PARAMS, registry?.defaults.env), spec.env, "env");
    case "simulation":
      return (["sim", "rigid"] as const).flatMap((key) =>
        fieldsOf(registry?.options?.[key]?.params ?? {}, scene[key], `scene.${key}`),
      );
    case "training": {
      // The project is kept in the runner's config
      const settings = { ...spec.training, wandb_project: wandbProject(cfg) };
      return fieldsOf(withDefaults(TRAINING_PARAMS, registry?.defaults.training), settings, "training");
    }
    case "network":
      return [...configFields("actor"), ...configFields("critic")];
    case "algorithm":
      return configFields("algorithm");
    case "runner": {
      // The others are in rows of their own
      const others = filterKeys(cfg, (key) => !["actor", "critic", "algorithm", "wandb_project"].includes(key));
      return fieldsOf(configParams(others), others, "training.cfg");
    }
    default:
      return [];
  }
}

function managerFields(id: string, item: string | undefined, spec: SpecData, registry: Registry | null): RowField[] {
  const index = spec.managers.findIndex((manager) => manager.id === id);
  const manager = spec.managers[index];
  const path = managerPath(index, id);
  if (item === undefined) {
    const isTerrain = managerType(registry, manager) === "terrain";
    const leftOut = [
      ...itemGroupsOf(manager, registry).map(({ param }) => param),
      ...(isTerrain ? paramsFromLayout(manager, spec) : []),
    ];
    const params = filterKeys(registry?.managers[manager.class]?.params ?? {}, (name) => !leftOut.includes(name));
    return fieldsOf(params, manager.args, path);
  }
  const group = itemGroupOf(manager, registry, item);
  if (!group) return [];
  const found = itemsIn(manager, group.param)[item];
  const value = isPlainObject(found) ? found : {};
  const itemPath = `${path}.${group.param}.${item}`;
  const call = isPlainObject(value.fn) ? value.fn : {};
  const args = isPlainObject(call.args) ? call.args : {};
  const info = registry?.functions[String(call.$fn)];
  const { settingParams, settingArgs } = splitItem(group.item, value);
  const ownRows = ["weight", "time_out"].filter((name) => name in value);
  return [
    ...ownRows.map((name) => ({ name, value: value[name], path: `${itemPath}.${name}` })),
    ...fieldsOf(info ? paramsInSpec(info, args, spec.managers, registry) : {}, args, `${itemPath}.fn.args`),
    ...fieldsOf(settingParams, settingArgs, itemPath),
  ];
}

export function rowFields({ selection }: SpecRow, spec: SpecData, registry: Registry | null): RowField[] {
  switch (selection.kind) {
    case "manager":
      return managerFields(selection.id, selection.item, spec, registry);
    case "scene":
      return sceneFields(selection.part, spec, registry);
    case "sensor": {
      const sensor = spec.scene.sensors?.[selection.name];
      if (!sensor) return [];
      const params = registry?.sensors?.[sensor.type]?.params ?? {};
      const path = `scene.sensors.${selection.name}`;
      const placement = sensor.site ? (["site"] as const) : (["link", "pos_offset", "euler_offset"] as const);
      return [
        ...placement.map((name) => ({ name, value: sensor[name], path: `${path}.${name}` })),
        ...fieldsOf(params, sensor.options, `${path}.options`),
      ];
    }
    case "object": {
      const objects = spec.scene.objects?.[selection.name];
      if (!objects) return [];
      const path = `scene.objects.${selection.name}`;
      return [
        ...fieldsOf(paramsFor(objects.shape, registry), objects, path),
        { name: "colors", value: objects.colors, path: `${path}.colors` },
      ];
    }
    default:
      return [];
  }
}
