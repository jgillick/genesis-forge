// The builder's outline: the spec's managers, grouped by what they're for, and the scene
import type { ManagerData, Registry, SpecData, SpecProblem } from "./api";
import type { ScenePart, Selection } from "./RobotView";
import { aboutOf, groupBy, managerPath, managerType } from "./spec";
import { selectionFor } from "./selection";

/**
 * Managers by what they're for, in about the order an environment is put together, with what
 * the outline calls a manager of each type when it's the only one. The first group's managers
 * go with the scene. Each has an icon, which stands for the group where the outline is too
 * narrow for its words; U+FE0E asks for the symbol as text, not as an emoji.
 */
const PURPOSES: { title: string; icon: string; types: Record<string, string> }[] = [
  { title: "Robot and world", icon: "⌂", types: { terrain: "Terrain map" } },
  { title: "How it moves", icon: "⚙\uFE0E", types: { actuator: "Actuators", action: "Actions" } },
  { title: "What it senses", icon: "◉", types: { observation: "Observations", command: "Commands", contact: "Contacts" } },
  { title: "What it learns from", icon: "★\uFE0E", types: { reward: "Rewards", termination: "Terminations" } },
  { title: "During episodes", icon: "↻", types: { entity: "Resets", event: "Events" } },
  { title: "Watching", icon: "◔", types: { monitor: "Monitors" } },
];
const purposeOf = (type: string) => {
  const i = PURPOSES.findIndex((p) => type in p.types);
  return i < 0 ? PURPOSES.length : i;
};

/** What the outline calls a manager: what it does, when it's the only one of its type, or else its id. */
export function managerTitle(spec: SpecData, registry: Registry | null, manager: ManagerData): { title: string; plain: boolean } {
  const type = managerType(registry, manager);
  const plain = PURPOSES[purposeOf(type)]?.types[type];
  const alone = spec.managers.filter((other) => managerType(registry, other) === type).length === 1;
  return plain && alone ? { title: plain, plain: true } : { title: manager.id, plain: false };
}

export function Outline({
  spec,
  registry,
  problems,
  selection,
  onSelect,
  onAddManager,
}: {
  spec: SpecData;
  registry: Registry | null;
  problems: SpecProblem[];
  selection: Selection;
  onSelect: (s: Selection) => void;
  onAddManager: (cls: string) => void;
}) {
  // A manager is selected whichever of its items is
  const isSelected = (s: Selection) =>
    s?.kind === "manager" ? selection?.kind === "manager" && selection.id === s.id : JSON.stringify(s) === JSON.stringify(selection);
  const item = (s: Selection, label: string, detail?: string, bad = false) => (
    <button
      key={JSON.stringify(s)}
      className={`outline-item${isSelected(s) ? " selected" : ""}`}
      onClick={() => onSelect(s)}
    >
      <span className="outline-label">{label}</span>
      {detail && <span className="outline-detail">{detail}</span>}
      {bad && <span className="dot status-failed" title="Has problems" />}
    </button>
  );
  const scenePart = (part: ScenePart, label: string, detail?: string) => {
    const bad = problems.some((p) => {
      const at = selectionFor(p.where, spec);
      return at?.kind === "scene" && at.part === part;
    });
    return item({ kind: "scene", part }, label, detail, bad);
  };

  const managerItem = (m: ManagerData) => {
    const { title, plain } = managerTitle(spec, registry, m);
    const path = managerPath(spec.managers.indexOf(m), m.id);
    // The id under the plain name, so the "→ robot_manager" of a reference can be found
    return item({ kind: "manager", id: m.id }, title, plain ? m.id : undefined, problems.some((p) => p.where.startsWith(path)));
  };
  const byPurpose = groupBy(spec.managers, (m) => String(purposeOf(managerType(registry, m))));
  const managersFor = (i: number) => (byPurpose.find(([k]) => k === String(i))?.[1] ?? []).map(managerItem);
  const addable = groupBy(Object.entries(registry?.managers ?? {}), ([, info]) => String(purposeOf(info.type))).sort(
    ([a], [b]) => Number(a) - Number(b),
  );

  return (
    <nav className="outline" aria-label="Spec">
      <div className="outline-group">
        <OutlineHeading title={PURPOSES[0].title} icon={PURPOSES[0].icon} />
        {scenePart("robot", "Robot", spec.scene.robot.file.split("/").pop())}
        {Object.entries(spec.scene.sensors ?? {}).map(([name, sensor]) =>
          item(
            { kind: "sensor", name },
            name,
            `${sensor.type} on ${sensor.link ?? "the base"}`,
            problems.some((p) => p.where.startsWith(`scene.sensors.${name}`)),
          ),
        )}
        {scenePart("terrain", "Terrain", spec.scene.terrain.type === "plane" ? "flat" : "grid")}
        {managersFor(0)}
        {scenePart("camera", "Camera", spec.scene.camera === null ? "off" : undefined)}
        {scenePart("simulation", "Simulation")}
      </div>
      {PURPOSES.map(
        ({ title, icon }, i) =>
          i > 0 &&
          managersFor(i).length > 0 && (
            <div key={title} className="outline-group">
              <OutlineHeading title={title} icon={icon} />
              {managersFor(i)}
            </div>
          ),
      )}
      {managersFor(PURPOSES.length).length > 0 && (
        <div className="outline-group">
          <OutlineHeading title="Other" icon="…" />
          {managersFor(PURPOSES.length)}
        </div>
      )}
      <div className="outline-group outline-adds">
        <select
          className="input add-manager"
          value=""
          onChange={(e) => e.target.value && onAddManager(e.target.value)}
          disabled={!registry}
          aria-label="Add a manager"
        >
          <option value="">+ Add a manager…</option>
          {addable.map(([purpose, classes]) => (
            <optgroup key={purpose} label={PURPOSES[Number(purpose)]?.title ?? "Other"}>
              {classes.map(([name, info]) => {
                // Its docstring's first sentence says what it's for
                const about = aboutOf(info.doc);
                return (
                  <option key={name} value={name} title={about}>
                    {name}
                    {about && ` — ${about.length > 70 ? `${about.slice(0, 68)}…` : about}`}
                  </option>
                );
              })}
            </optgroup>
          ))}
        </select>
      </div>
      <div className="outline-group">
        <OutlineHeading title="Training" icon={"▶\uFE0E"} />
        {scenePart("training", "Training")}
        {scenePart("imports", "Your code", spec.imports?.length ? `${spec.imports.length} module${spec.imports.length > 1 ? "s" : ""}` : undefined)}
      </div>
    </nav>
  );
}

/** The managers to move between, grouped as the outline groups them, in place of the page's title. */
export function PageSwitcher({
  spec,
  registry,
  current,
  onSelect,
}: {
  spec: SpecData;
  registry: Registry | null;
  current: string;
  onSelect: (id: string) => void;
}) {
  const groups = [...PURPOSES, { title: "Other", icon: "", types: {} }]
    .map((purpose, i) => ({ title: purpose.title, managers: spec.managers.filter((m) => purposeOf(managerType(registry, m)) === i) }))
    .filter((g) => g.managers.length);
  return (
    <select className="page-switcher" value={current} onChange={(e) => onSelect(e.target.value)} aria-label="Go to another manager">
      {groups.map((g) => (
        <optgroup key={g.title} label={g.title}>
          {g.managers.map((m) => (
            <option key={m.id} value={m.id}>
              {managerTitle(spec, registry, m).title}
            </option>
          ))}
        </optgroup>
      ))}
    </select>
  );
}

/** A group's heading, and its icon, which is all of it the narrow outline shows. */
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
