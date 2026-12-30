// A spec as rows: one for each thing you can open, by the name the spec gives it
import type { ScenePart, Selection } from "../builder/selection";
import { selectionHashItem } from "../builder/selection";
import { pageSelection } from "../builder/pageSelection";
import { hasJointPage } from "../inspectors/hasJointPage";
import { layoutOfTerrain } from "../inspectors/terrain";
import { itemGroupsOf, itemsIn } from "../pages/items";
import type { ManagerData, Registry, SpecData } from "../shared/api";
import { filterKeys, isPlainObject } from "../shared/json";
import { managerType } from "../shared/managers";
import { aboutOf, capitalize, fileName, objectsLabel } from "../shared/words";
import { partOfSection, sectionsForType } from "./parts";
import type { PartId, SectionId } from "./parts";
import { keySetting, listDetail, rewardDetail } from "./rowDetails";
import type { RowDetail } from "./rowDetails";

export interface SpecRow {
  /** Identifies the row, and is what the URL calls it */
  key: string;
  selection: NonNullable<Selection>;
  section: SectionId;
  /** What the spec calls it */
  name: string;
  /** The first sentence of its docstring. Empty if it has none. */
  about: string;
  /** Its most telling setting, shown at the end of the row */
  detail: RowDetail | null;
  /** The part of the spec it shows */
  value: unknown;
  /** Whether it's a manager with a list of items, which have rows of their own */
  isList: boolean;
}

/** The group of observations a spec's policy sees, unless its training settings name others. */
const POLICY_GROUP = "policy";

/** The names of the observation groups that the policy sees. The others are only used in training. */
export function policyGroups(spec: SpecData): string[] {
  const cfg = spec.training?.cfg;
  const groups = isPlainObject(cfg) && isPlainObject(cfg.obs_groups) ? cfg.obs_groups.actor : undefined;
  return Array.isArray(groups) ? groups.map(String) : [POLICY_GROUP];
}

const observationGroup = (manager: ManagerData): string => String(manager.args.name ?? POLICY_GROUP);

type RowParts = Pick<SpecRow, "selection" | "section" | "name" | "value"> & Partial<SpecRow>;

const makeRow = (parts: RowParts): SpecRow => ({
  key: selectionHashItem(parts.selection) ?? "",
  about: "",
  detail: null,
  isList: false,
  ...parts,
});

/** What an item's function does, from its docstring, or the function's name if it has none. */
function itemAbout(item: Record<string, unknown>, registry: Registry | null): string {
  const call = isPlainObject(item.fn) ? item.fn : {};
  if ("$code" in call) return "Python the builder can't edit";
  const name = String(call.$fn ?? "");
  return aboutOf(registry?.functions[name]?.doc) || name || "No function yet";
}

/** The section that a manager's items go in. Observations that the policy doesn't see are apart from the ones it does. */
export function managerSection(manager: ManagerData, spec: SpecData, registry: Registry | null): SectionId {
  const type = managerType(registry, manager);
  const isForTraining = type === "observation" && !policyGroups(spec).includes(observationGroup(manager));
  return isForTraining ? "privileged" : sectionsForType(type).items;
}

/** The section an event goes in, by the event manager's argument it's in. A deprecated one runs on reset too. */
const eventSection = (param: string): SectionId =>
  param === "on_startup" || param === "on_interval" ? param : "on_reset";

function managerRows(manager: ManagerData, spec: SpecData, registry: Registry | null): SpecRow[] {
  const type = managerType(registry, manager);
  // The terrain's row has its managers' settings
  if (type === "terrain") return [];
  const section = managerSection(manager, spec, registry);
  const groups = itemGroupsOf(manager, registry);
  const items = groups.flatMap(({ param }) =>
    Object.entries(itemsIn(manager, param)).map(([name, value]) => {
      const item = isPlainObject(value) ? value : {};
      return makeRow({
        selection: { kind: "manager", id: manager.id, item: name },
        section: type === "event" ? eventSection(param) : section,
        name,
        about: itemAbout(item, registry),
        detail: type === "reward" ? rewardDetail(item.weight) : keySetting(param, item),
        value,
      });
    }),
  );
  // A monitor has something to chart without any items of its own
  const isList = groups.length > 0 && type !== "monitor";
  const itemParams = groups.map(({ param }) => param);
  const ownArgs = filterKeys(manager.args, (name) => !itemParams.includes(name));
  const own = makeRow({
    selection: { kind: "manager", id: manager.id },
    section: sectionsForType(type).manager ?? section,
    name: manager.id,
    about: aboutOf(registry?.managers[manager.class]?.doc) || manager.class,
    detail: isList ? listDetail(type, manager.args) : keySetting("", manager.args),
    value: ownArgs,
    isList,
  });
  return isList ? [...items, own] : [own, ...items];
}

const part = (name: ScenePart) => ({ kind: "scene", part: name }) as const;

/** The rows for the training library's config. A spec can leave the first two to the library. */
function learningRows(cfg: Record<string, unknown>): SpecRow[] {
  const { actor, critic, algorithm } = cfg;
  const rows: SpecRow[] = [];
  const hasNetwork = isPlainObject(actor);
  if (hasNetwork) {
    const layers = Array.isArray(actor.hidden_dims) ? actor.hidden_dims.join(", ") : null;
    rows.push(
      makeRow({
        selection: part("network"),
        section: "learning",
        name: "actor, critic",
        about: "The neural networks",
        detail: layers === null ? null : { text: layers },
        value: { actor, critic },
      }),
    );
  }
  const hasAlgorithm = isPlainObject(algorithm);
  if (hasAlgorithm) {
    rows.push(
      makeRow({
        selection: part("algorithm"),
        section: "learning",
        name: "algorithm",
        about: "The settings of the algorithm that trains the policy",
        value: algorithm,
      }),
    );
  }
  rows.push(
    makeRow({
      selection: part("runner"),
      section: "learning",
      name: "cfg",
      about: "The whole rsl_rl config, as JSON",
      value: cfg,
    }),
  );
  return rows;
}

/** The rows for the robot, the ground, and the rest of what isn't a manager. */
function sceneRows(spec: SpecData, registry: Registry | null): SpecRow[] {
  const { scene, training = {} } = spec;
  const cfg = isPlainObject(training.cfg) ? training.cfg : {};
  const env = { ...registry?.defaults.env, ...spec.env };
  const settings = { ...registry?.defaults.training, ...training };
  const subterrains = layoutOfTerrain(scene).grid.flat();
  const terrainManagers = spec.managers.filter((manager) => managerType(registry, manager) === "terrain");

  return [
    makeRow({
      selection: part("robot"),
      section: "robot",
      name: fileName(scene.robot.file),
      value: scene.robot,
    }),
    ...Object.entries(scene.sensors ?? {}).map(([name, sensor]) =>
      makeRow({
        selection: { kind: "sensor", name },
        section: "sensors",
        name,
        about: aboutOf(registry?.sensors?.[sensor.type]?.doc),
        detail: { text: sensor.type },
        value: sensor,
      }),
    ),
    makeRow({
      selection: part("terrain"),
      section: "terrain",
      name: "terrain",
      detail: { text: subterrains.length === 1 ? String(subterrains[0].type) : `${subterrains.length} subterrains` },
      value: [scene.terrain, terrainManagers.map((manager) => manager.args)],
    }),
    ...Object.entries(scene.objects ?? {}).map(([name, objects]) =>
      makeRow({
        selection: { kind: "object", name },
        section: "terrain",
        name,
        detail: { text: capitalize(objectsLabel(objects)) },
        value: objects,
      }),
    ),
    makeRow({
      selection: part("training"),
      section: "run",
      name: "training",
      about: "The number of environments and iterations, and how often to record a video",
      detail: { text: `${Number(settings.num_envs).toLocaleString("en-US")} envs` },
      value: training,
    }),
    makeRow({
      selection: part("env"),
      section: "run",
      name: "env",
      about: "The episode length and time step",
      detail: env.max_episode_length_sec == null ? null : { text: `${env.max_episode_length_sec} s` },
      value: spec.env,
    }),
    makeRow({
      selection: part("simulation"),
      section: "simulation",
      name: "sim",
      about: "Genesis's simulator and rigid solver options",
      value: scene.sim,
    }),
    makeRow({
      selection: part("camera"),
      section: "simulation",
      name: "camera",
      about: "Records the training videos",
      detail: scene.camera === null ? { text: "off" } : null,
      value: scene.camera,
    }),
    makeRow({
      selection: part("imports"),
      section: "code",
      name: "imports",
      about: "Your own Python modules",
      detail: spec.imports?.length ? { text: spec.imports.join(", ") } : null,
      value: spec.imports,
    }),
    ...learningRows(cfg),
  ];
}

/** Everything in a spec you can open, in the order its section lists it. */
export const specRows = (spec: SpecData, registry: Registry | null): SpecRow[] => [
  ...sceneRows(spec, registry),
  ...spec.managers.flatMap((manager) => managerRows(manager, spec, registry)),
];

/** The key of the row a selection is in. A joint is in its manager's row. Null for a whole part, or nothing. */
export function rowKeyOf(selection: Selection, spec: SpecData, registry: Registry | null): string | null {
  const shown = pageSelection(selection, spec, registry);
  if (!shown || shown.kind === "part") return null;
  if (shown.kind !== "manager" || !shown.item) return selectionHashItem(shown);
  const manager = spec.managers.find(({ id }) => id === shown.id);
  const isJoint = hasJointPage(manager, registry);
  return selectionHashItem(isJoint ? { kind: "manager", id: shown.id } : shown);
}

/** The part a selection is in. Null when nothing's open. */
export function partOf(
  selection: Selection,
  rows: SpecRow[],
  spec: SpecData,
  registry: Registry | null,
): PartId | null {
  if (!selection) return null;
  if (selection.kind === "part") return selection.part;
  const key = rowKeyOf(selection, spec, registry);
  const row = rows.find((candidate) => candidate.key === key);
  if (row) return partOfSection(row.section);
  // What was selected is gone from the spec, so stay in the part it was in
  switch (selection.kind) {
    case "sensor":
      return "sensors";
    case "object":
      return "scene";
    case "manager": {
      const manager = spec.managers.find(({ id }) => id === selection.id);
      return manager ? partOfSection(managerSection(manager, spec, registry)) : null;
    }
    default:
      return null;
  }
}
