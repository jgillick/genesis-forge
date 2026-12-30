// The settings in each row, to search
import { managerPath } from "../shared/managers";
import { shownParams } from "../forms/paramVisibility";
import { splitItem } from "../forms/itemSettings";
import { configParams } from "../inspectors/configParams";
import { paramsFor } from "../inspectors/objectParams";
import { CAMERA_PARAMS, ENV_PARAMS, ROBOT_PARAMS, TRAINING_PARAMS, withDefaults } from "../inspectors/sceneParams";
import { layoutOfTerrain } from "../inspectors/terrain";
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
    case "terrain":
      return fieldsOf(registry?.terrain_layout?.params ?? {}, layoutOfTerrain(scene).options, "scene.terrain.options");
    case "camera":
      return fieldsOf(withDefaults(CAMERA_PARAMS, registry?.defaults.camera), scene.camera, "scene.camera");
    case "env":
      return fieldsOf(withDefaults(ENV_PARAMS, registry?.defaults.env), spec.env, "env");
    case "simulation":
      return (["sim", "rigid"] as const).flatMap((key) =>
        fieldsOf(registry?.options?.[key]?.params ?? {}, scene[key], `scene.${key}`),
      );
    case "training":
      return fieldsOf(withDefaults(TRAINING_PARAMS, registry?.defaults.training), spec.training, "training");
    case "network":
      return [...configFields("actor"), ...configFields("critic")];
    case "algorithm":
      return configFields("algorithm");
    default:
      return [];
  }
}

function managerFields(id: string, item: string | undefined, spec: SpecData, registry: Registry | null): RowField[] {
  const index = spec.managers.findIndex((manager) => manager.id === id);
  const manager = spec.managers[index];
  const path = managerPath(index, id);
  if (item === undefined) {
    const itemParams = itemGroupsOf(manager, registry).map(({ param }) => param);
    const params = filterKeys(registry?.managers[manager.class]?.params ?? {}, (name) => !itemParams.includes(name));
    return fieldsOf(params, manager.args, path);
  }
  const group = itemGroupOf(manager, registry, item);
  if (!group) return [];
  const found = itemsIn(manager, group.param)[item];
  const value = isPlainObject(found) ? found : {};
  const itemPath = `${path}.${group.param}.${item}`;
  const call = isPlainObject(value.fn) ? value.fn : {};
  const { settingParams, settingArgs } = splitItem(group.item, value);
  const weight = "weight" in value ? [{ name: "weight", value: value.weight, path: `${itemPath}.weight` }] : [];
  return [
    ...weight,
    ...fieldsOf(registry?.functions[String(call.$fn)]?.params ?? {}, call.args, `${itemPath}.fn.args`),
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
      const params = registry?.sensors?.[sensor?.type ?? ""]?.params ?? {};
      return fieldsOf(params, sensor?.options, `scene.sensors.${selection.name}.options`);
    }
    case "object": {
      const objects = spec.scene.objects?.[selection.name];
      return objects ? fieldsOf(paramsFor(objects.shape, registry), objects, `scene.objects.${selection.name}`) : [];
    }
    default:
      return [];
  }
}
