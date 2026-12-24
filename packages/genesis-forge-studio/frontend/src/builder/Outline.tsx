// The builder's outline: the scene, and the spec's managers grouped by what they're for
import type { ReactNode } from "react";
import { OBJECT_SHAPES } from "../shared/api";
import type { ManagerData, ObjectShape, Registry, SensorData, SpecData, SpecProblem } from "../shared/api";
import { type Choice, Picker } from "../forms/FnPicker";
import { QUICK_SENSORS } from "../robot/RobotView";
import type { Selection } from "./selection";
import { aboutOf, groupBy, managerPath, managerType, objectsLabel } from "../shared/spec";
import { type ScenePart, selectionFor } from "./selection";

/** A group in the outline, for the managers that share a purpose. */
interface Purpose {
  title: string;
  /**
   * Stands for the group when the outline is too narrow for words. U+FE0E after a symbol makes
   * the browser draw it as text, not as an emoji.
   */
  icon: string;
  /** The manager types in the group, and what to call the only manager of that type */
  types: Record<string, string>;
}

// The first group also holds the scene: the robot, its sensors, the terrain and so on
const WORLD: Purpose = { title: "Robot and world", icon: "⌂", types: { terrain: "Terrain map" } };
// For managers of a type that no group lists
const OTHER: Purpose = { title: "Other", icon: "…", types: {} };

// In about the order you put an environment together
const PURPOSES: Purpose[] = [
  WORLD,
  { title: "How it moves", icon: "⚙\uFE0E", types: { actuator: "Actuators", action: "Actions" } },
  { title: "What it senses", icon: "◉", types: { observation: "Observations", contact: "Contacts" } },
  { title: "What it's asked to do", icon: "→", types: { command: "Commands" } },
  { title: "What it learns from", icon: "★\uFE0E", types: { reward: "Rewards", termination: "Terminations" } },
  { title: "During episodes", icon: "↻", types: { event: "Events" } },
  { title: "Watching", icon: "◔", types: { monitor: "Monitors" } },
  OTHER,
];

/**
 * The managers needed to train, with the text of Train's warning. Training fails without actions
 * or observations, and learns nothing without rewards.
 */
export const NEEDED_TO_TRAIN: Record<string, string> = {
  action: "Actions, for what the policy controls",
  observation: "Observations, for what the policy sees",
  reward: "Rewards, for what it learns from",
};

/** The group that a type of manager goes in. */
const purposeOf = (type: string): Purpose => PURPOSES.find((purpose) => type in purpose.types) ?? OTHER;

/**
 * What the outline calls a manager. The only manager of its type gets a plain name, like
 * "Rewards". Otherwise it's called by its id.
 */
export function managerTitle(
  spec: SpecData,
  registry: Registry | null,
  manager: ManagerData,
): { title: string; plain: boolean } {
  const type = managerType(registry, manager);
  const plainName = purposeOf(type).types[type];
  const sameType = spec.managers.filter((other) => managerType(registry, other) === type);
  const isOnlyOne = sameType.length === 1;
  return plainName && isOnlyOne ? { title: plainName, plain: true } : { title: manager.id, plain: false };
}

/** The managers you can add. You can search by class name, plain name (like "Rewards") or description. */
function managerChoices(registry: Registry | null): Choice[] {
  const available = Object.entries(registry?.managers ?? {}).filter(([, info]) => !info.deprecated);
  const choices = available.map(([name, info]) => {
    const purpose = purposeOf(info.type);
    const plainName = purpose.types[info.type] ?? "";
    // "Other" isn't something you'd search for
    const searchableGroup = purpose === OTHER ? "" : purpose.title;
    return {
      name,
      short: name,
      group: purpose.title,
      about: aboutOf(info.doc),
      tags: [],
      text: `${name} ${plainName} ${searchableGroup} ${info.doc}`.toLowerCase(),
      order: PURPOSES.indexOf(purpose),
    };
  });
  return choices.sort((before, after) => before.order - after.order || before.name.localeCompare(after.name));
}

/** The sensors you can add, with the most used ones first. */
function sensorChoices(registry: Registry | null): Choice[] {
  const rankOf = (type: string) => (QUICK_SENSORS.includes(type) ? QUICK_SENSORS.indexOf(type) : QUICK_SENSORS.length);
  const sensors = Object.entries(registry?.sensors ?? {});
  sensors.sort(([before], [after]) => rankOf(before) - rankOf(after) || before.localeCompare(after));
  return sensors.map(([type, info]) => ({
    name: type,
    short: type,
    group: QUICK_SENSORS.includes(type) ? "Most used" : "More sensors",
    about: aboutOf(info.doc),
    tags: [],
    text: `${type} ${info.doc}`.toLowerCase(),
  }));
}

const SHAPE_CHOICES: Choice[] = Object.keys(OBJECT_SHAPES).map((shape) => ({
  name: shape,
  short: shape,
  group: "Shapes",
  about: "Obstacles, goals or anything else to put in the scene",
  tags: [],
  text: `${shape} object obstacle goal`.toLowerCase(),
}));

/** A sensor's type and where it is, like "IMU on base". */
function sensorDetail(sensor: SensorData): string {
  const place = sensor.site ? `site ${sensor.site}` : (sensor.link ?? "the base");
  return `${sensor.type} on ${place}`;
}

interface OutlineProps {
  spec: SpecData;
  registry: Registry | null;
  problems: SpecProblem[];
  selection: Selection;
  onSelect: (selection: Selection) => void;
  /** Add a manager of this class */
  onAddManager: (className: string) => void;
  /** Add a sensor of this type to the robot's base. You can move it afterwards. */
  onAddSensor: (type: string) => void;
  /** Add a group of objects of this shape, like obstacles */
  onAddObjects: (shape: ObjectShape) => void;
}

export function Outline({
  spec,
  registry,
  problems,
  selection,
  onSelect,
  onAddManager,
  onAddSensor,
  onAddObjects,
}: OutlineProps) {
  const isSelected = (target: Selection) => {
    // A manager stays selected in the outline while one of its items is open
    if (target?.kind === "manager") return selection?.kind === "manager" && selection.id === target.id;
    return JSON.stringify(target) === JSON.stringify(selection);
  };
  const hasProblemUnder = (path: string) => problems.some((problem) => problem.where.startsWith(path));

  const outlineItem = (target: Selection, label: string, detail?: string, hasProblems = false) => (
    <OutlineItem
      key={JSON.stringify(target)}
      label={label}
      detail={detail}
      selected={isSelected(target)}
      hasProblems={hasProblems}
      onClick={() => onSelect(target)}
    />
  );

  const scenePart = (part: ScenePart, label: string, detail?: string) => {
    const hasProblems = problems.some((problem) => {
      const place = selectionFor(problem.where, spec);
      return place?.kind === "scene" && place.part === part;
    });
    return outlineItem({ kind: "scene", part }, label, detail, hasProblems);
  };

  const managerItem = (manager: ManagerData) => {
    const { title, plain } = managerTitle(spec, registry, manager);
    const path = managerPath(spec.managers.indexOf(manager), manager.id);
    // Show the id under a plain name, so you can find the manager a reference names
    const detail = plain ? manager.id : undefined;
    return outlineItem({ kind: "manager", id: manager.id }, title, detail, hasProblemUnder(path));
  };

  const addableManagers = managerChoices(registry);
  /** A box in the place of a missing manager, which adds one of its type */
  const neededManager = (type: string, plainName: string) => (
    <Picker
      key={type}
      className="add-manager needed-manager"
      choices={addableManagers.filter((choice) => registry?.managers[choice.name]?.type === type)}
      placeholder={plainName}
      searchHint={`Find a manager for the ${plainName.toLowerCase()}`}
      onPick={onAddManager}
      floating
    />
  );

  const managersByGroup = new Map(groupBy(spec.managers, (manager) => purposeOf(managerType(registry, manager)).title));
  const usedTypes = new Set(spec.managers.map((manager) => managerType(registry, manager)));
  /** A group's managers, then a box for each one that's missing and needed to train */
  const managersFor = (purpose: Purpose): ReactNode[] => {
    const managers = managersByGroup.get(purpose.title) ?? [];
    const neededTypes = Object.keys(NEEDED_TO_TRAIN).filter((type) => type in purpose.types);
    // Without the catalog, no manager's type is known, so none can be called missing
    const missingTypes = registry ? neededTypes.filter((type) => !usedTypes.has(type)) : [];
    return [...managers.map(managerItem), ...missingTypes.map((type) => neededManager(type, purpose.types[type]))];
  };

  const managerGroups = PURPOSES.filter((purpose) => purpose !== WORLD)
    .map((purpose) => ({ purpose, contents: managersFor(purpose) }))
    .filter(({ contents }) => contents.length > 0);

  const { robot, terrain, camera } = spec.scene;
  const sensors = spec.scene.sensors ?? {};
  const objects = spec.scene.objects ?? {};
  const importCount = spec.imports?.length ?? 0;
  const importsDetail = importCount ? `${importCount} module${importCount > 1 ? "s" : ""}` : undefined;

  return (
    <nav className="outline" aria-label="Spec">
      <div className="outline-group">
        <OutlineHeading title={WORLD.title} icon={WORLD.icon} />
        {scenePart("robot", "Robot", robot.file.split("/").pop())}
        {Object.entries(sensors).map(([name, sensor]) =>
          outlineItem({ kind: "sensor", name }, name, sensorDetail(sensor), hasProblemUnder(`scene.sensors.${name}`)),
        )}
        <Picker
          className="add-manager"
          choices={sensorChoices(registry)}
          placeholder="+ Add a sensor…"
          searchHint="Find a sensor, by name or by what it measures"
          onPick={onAddSensor}
          floating
        />
        {scenePart("terrain", "Terrain", terrain.type === "plane" ? "flat" : "grid")}
        {Object.entries(objects).map(([name, group]) =>
          outlineItem({ kind: "object", name }, name, objectsLabel(group), hasProblemUnder(`scene.objects.${name}`)),
        )}
        <Picker
          className="add-manager"
          choices={SHAPE_CHOICES}
          placeholder="+ Add objects…"
          searchHint="Find a shape"
          onPick={(shape) => onAddObjects(shape as ObjectShape)}
          floating
        />
        {managersFor(WORLD)}
        {scenePart("camera", "Camera", camera === null ? "off" : undefined)}
        {scenePart("simulation", "Simulation")}
      </div>
      {managerGroups.map(({ purpose, contents }) => (
        <div key={purpose.title} className="outline-group">
          <OutlineHeading title={purpose.title} icon={purpose.icon} />
          {contents}
        </div>
      ))}
      <div className="outline-group outline-adds">
        <Picker
          className="add-manager"
          choices={addableManagers}
          placeholder="+ Add a manager…"
          searchHint="Find a manager, by name or by what it does"
          onPick={onAddManager}
          floating
        />
      </div>
      <div className="outline-group">
        <OutlineHeading title="Training" icon={"▶\uFE0E"} />
        {scenePart("training", "Training")}
        {scenePart("imports", "Your code", importsDetail)}
      </div>
    </nav>
  );
}

interface OutlineItemProps {
  label: string;
  /** Small text beside the label, like a manager's id */
  detail?: string;
  selected: boolean;
  hasProblems: boolean;
  onClick: () => void;
}

/** A button that opens one part of the spec. */
function OutlineItem({ label, detail, selected, hasProblems, onClick }: OutlineItemProps) {
  return (
    <button
      className={`outline-item${selected ? " selected" : ""}`}
      aria-current={selected || undefined}
      onClick={onClick}
    >
      <span className="outline-label">{label}</span>
      {detail && <span className="outline-detail">{detail}</span>}
      {hasProblems && <span className="dot status-failed" role="img" aria-label="Has problems" title="Has problems" />}
    </button>
  );
}

interface PageSwitcherProps {
  spec: SpecData;
  registry: Registry | null;
  /** The id of the manager that's open */
  current: string;
  onSelect: (id: string) => void;
}

/** A menu of the managers, in the outline's groups. It takes the place of the page's title. */
export function PageSwitcher({ spec, registry, current, onSelect }: PageSwitcherProps) {
  const groups = PURPOSES.map((purpose) => ({
    title: purpose.title,
    managers: spec.managers.filter((manager) => purposeOf(managerType(registry, manager)) === purpose),
  })).filter((group) => group.managers.length > 0);
  return (
    <select
      className="page-switcher"
      value={current}
      onChange={(event) => onSelect(event.target.value)}
      aria-label="Go to another manager"
    >
      {groups.map((group) => (
        <optgroup key={group.title} label={group.title}>
          {group.managers.map((manager) => (
            <option key={manager.id} value={manager.id}>
              {managerTitle(spec, registry, manager).title}
            </option>
          ))}
        </optgroup>
      ))}
    </select>
  );
}

/** A group's heading. A narrow outline shows only the icon. */
function OutlineHeading({ title, icon }: { title: string; icon: string }) {
  return (
    <div className="outline-heading">
      <span className="outline-icon" aria-hidden title={title}>
        {icon}
      </span>
      <span className="outline-heading-text">{title}</span>
    </div>
  );
}
