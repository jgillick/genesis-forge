// The inspector: the settings of what's selected, like a manager, an item, a sensor or a link
import { Fragment, MutableRefObject } from "react";
import type { ManagerData, Registry, RobotLink, RobotPreview, RobotSite, SensorData, SpecData } from "../shared/api";
import { movableJoints } from "../robot/pose";
import { JointSlider, Posing } from "../robot/PosePanel";
import { QUICK_SENSORS, siteOffsets } from "../robot/RobotView";
import type { ViewHandle } from "../robot/view";
import type { Mount, Selection } from "../builder/selection";
import { DocText, RenameInput, Row } from "../forms/inputs";
import { ItemEditor, ParamsForm, Problems, ValueField } from "../forms/SchemaForm";
import { JointInspector, jointsOf, perJointParams } from "../pages/JointTable";
import {
  aboutOf,
  countRefs,
  isPlainObject,
  managerIdProblem,
  managerPath,
  nameProblem,
  renameRefs,
  vector,
} from "../shared/spec";
import { managerTitle } from "../builder/Outline";
import { ObjectInspector } from "./ObjectInspector";
import { SceneInspector } from "./SceneInspector";
import { itemGroupOf, itemGroupsOf, itemNoun } from "../pages/items";
import type { SpecEdit } from "../builder/useSpecHistory";

/**
 * Whether a manager's page is a table of joints: one that drives them, or an action manager with
 * settings per joint.
 */
export function hasJointPage(manager: ManagerData | undefined, registry: Registry | null) {
  const info = manager && registry?.managers[manager.class];
  if (!info) return false;
  return info.kinds.includes("ActuatorManager") || (info.type === "action" && perJointParams(info.params).length > 0);
}

/** A copy of a record with one key renamed, in the same place. */
const renameKey = <T,>(record: Record<string, T>, from: string, to: string): Record<string, T> =>
  Object.fromEntries(Object.entries(record).map(([key, value]) => [key === from ? to : key, value]));

/** How many arguments in the spec's managers refer to something, by the name a $ref uses. */
const countManagerRefs = (managers: ManagerData[], ref: string) =>
  managers.reduce((total, manager) => total + countRefs(manager.args, ref), 0);

const NO_OFFSET = [0, 0, 0];
// How far a quaternion's w can be from 1 or -1 and still mean no rotation
const NO_ROTATION_TOLERANCE = 1e-6;

const formatVector = (values: number[]) => values.map((value) => value.toFixed(3)).join(", ");
const formatLimit = (limit: number | null) => (limit === null ? "∞" : limit.toFixed(3));

export interface InspectorProps {
  /** Moves the 3D view to the spec's camera, and reads where the 3D view is */
  view: MutableRefObject<ViewHandle | null>;
  experimentId: string;
  spec: SpecData;
  registry: Registry | null;
  preview: RobotPreview | null;
  posing: Posing;
  selection: Selection;
  onSelect: (selection: Selection) => void;
  edit: SpecEdit;
  onAddSensor: (mount: Mount, type: string) => void;
  /** A param that the page in the middle already edits, like a command manager's range. The
   *  manager's settings leave this param out, so there's one place to change it. */
  drawn?: string;
}

export function Inspector(props: InspectorProps) {
  const { selection, spec, registry, preview, edit, onSelect } = props;
  if (!selection) {
    return <p className="muted inspector-empty">Pick something on the left, or a link or site of the robot.</p>;
  }
  switch (selection.kind) {
    case "manager": {
      if (!selection.item) return <ManagerInspector {...props} id={selection.id} />;
      const index = spec.managers.findIndex((manager) => manager.id === selection.id);
      const manager = spec.managers[index];
      const isJointPage = hasJointPage(manager, registry);
      if (!isJointPage) return <ItemInspector {...props} id={selection.id} itemName={selection.item} />;
      return (
        <JointInspector
          manager={manager}
          params={registry?.managers[manager.class]?.params ?? {}}
          joints={preview ? jointsOf(manager, spec, registry, movableJoints(preview)) : null}
          joint={selection.item}
          title={managerTitle(spec, registry, manager).title}
          onBack={() => onSelect({ kind: "manager", id: manager.id })}
          onChange={(args) =>
            edit((draft) => {
              draft.managers[index].args = args;
            })
          }
        />
      );
    }
    case "sensor":
      return <SensorInspector {...props} name={selection.name} />;
    case "object":
      return <ObjectInspector {...props} name={selection.name} />;
    case "link":
      return <LinkInspector {...props} name={selection.name} />;
    case "site":
      return <SiteInspector {...props} name={selection.name} />;
    case "scene":
      return <SceneInspector {...props} part={selection.part} />;
  }
}

type ManagerInspectorProps = Pick<InspectorProps, "spec" | "registry" | "edit" | "onSelect" | "drawn"> & {
  id: string;
};

/** A manager's id and arguments. */
function ManagerInspector({ spec, registry, edit, onSelect, id, drawn }: ManagerInspectorProps) {
  const index = spec.managers.findIndex((candidate) => candidate.id === id);
  const manager = spec.managers[index];
  if (!manager) return <p className="muted inspector-empty">There's no manager '{id}' any more.</p>;
  const info = registry?.managers[manager.class];
  const path = managerPath(index, manager.id);
  // The page in the middle edits the manager's items, and the `drawn` param. Leave those out here.
  const onPage = new Set(itemGroupsOf(manager, registry).map((group) => group.param));
  if (drawn) onPage.add(drawn);
  const params = Object.fromEntries(Object.entries(info?.params ?? {}).filter(([name]) => !onPage.has(name)));
  const args = Object.fromEntries(Object.entries(manager.args).filter(([name]) => !onPage.has(name)));
  const argsOnPage = Object.fromEntries(Object.entries(manager.args).filter(([name]) => onPage.has(name)));

  const otherManagers = spec.managers.filter((other) => other.id !== id);
  const references = countManagerRefs(otherManagers, id);
  const referrers = otherManagers.filter((other) => countRefs(other.args, id) > 0);

  const rename = (to: string) => {
    const takenIds = spec.managers.map((other) => other.id);
    const problem = managerIdProblem(to, takenIds);
    if (problem) return problem;
    edit((draft) => {
      draft.managers = renameRefs(draft.managers, id, to);
      draft.managers[index].id = to;
    });
    onSelect({ kind: "manager", id: to });
    return null;
  };
  const remove = () => {
    const agreed =
      references === 0 ||
      confirm(
        `${references} argument${references > 1 ? "s" : ""} of other managers point to '${id}', and will be left pointing at nothing. Remove it anyway?`,
      );
    if (!agreed) return;
    edit((draft) => {
      draft.managers.splice(index, 1);
    });
    onSelect(null);
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">{manager.class}</span>
        <h2>{manager.id}</h2>
        {info?.doc && <DocText text={info.doc} />}
      </header>
      <Row label="id" hint="What other managers' $refs call it">
        <RenameInput value={manager.id} onRename={rename} />
        {references > 0 && (
          <span className="muted small referrers">
            {references} reference{references > 1 ? "s" : ""}, from{" "}
            {referrers.map((referrer, position) => (
              <Fragment key={referrer.id}>
                {position > 0 && ", "}
                <button className="link-button" onClick={() => onSelect({ kind: "manager", id: referrer.id })}>
                  {referrer.id}
                </button>
              </Fragment>
            ))}
          </span>
        )}
      </Row>
      {/* ParamsForm shows these problems. Show them here only when the class isn't in the catalog. */}
      {!info && <Problems path={path} />}
      {info && (
        <ParamsForm
          params={params}
          args={args}
          path={path}
          onChange={(changedArgs) =>
            edit((draft) => {
              draft.managers[index].args = { ...changedArgs, ...argsOnPage };
            })
          }
        />
      )}
      {registry && !info && (
        <p className="bad">'{manager.class}' isn't a manager the catalog knows. Add its module under Your code.</p>
      )}
      {!registry && <p className="muted">Reading the catalog…</p>}
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove {manager.id}
        </button>
      </div>
    </div>
  );
}

type ItemInspectorProps = Pick<InspectorProps, "spec" | "registry" | "edit" | "onSelect"> & {
  id: string;
  itemName: string;
};

/** One item of a manager, like a reward, picked in the table beside the inspector. */
function ItemInspector({ spec, registry, edit, onSelect, id, itemName }: ItemInspectorProps) {
  const index = spec.managers.findIndex((candidate) => candidate.id === id);
  const manager = spec.managers[index];
  const group = itemGroupOf(manager, registry, itemName);
  const groupValue = group ? manager?.args[group.param] : undefined;
  const items = isPlainObject(groupValue) ? groupValue : null;
  if (!manager || !group || !items || !(itemName in items)) {
    return (
      <p className="muted inspector-empty">
        There's no '{itemName}' in {id} any more.
      </p>
    );
  }
  const path = `${managerPath(index, manager.id)}.${group.param}.${itemName}`;
  const setItems = (next: Record<string, unknown>) =>
    edit((draft) => {
      draft.managers[index].args[group.param] = next;
    });
  const rename = (to: string) => {
    if (!to || to === itemName || to in items) return `'${to}' is already taken.`;
    setItems(renameKey(items, itemName, to));
    onSelect({ kind: "manager", id, item: to });
    return null;
  };
  const remove = () => {
    const { [itemName]: _, ...otherItems } = items;
    setItems(otherItems);
    onSelect({ kind: "manager", id });
  };
  const noun = itemNoun(group.item.title ?? "item");

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <button className="link-button crumb" onClick={() => onSelect({ kind: "manager", id })}>
          {managerTitle(spec, registry, manager).title} ›
        </button>
        <h2>{itemName}</h2>
      </header>
      <ItemEditor
        name={itemName}
        item={group.item}
        value={items[itemName]}
        path={path}
        onChange={(next) => setItems({ ...items, [itemName]: next })}
        onRename={rename}
        withWeight
      />
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove this {noun}
        </button>
      </div>
    </div>
  );
}

/**
 * What a sensor is mounted on, as the value of the "mounted on" menu: "link:<name>", "site:<name>",
 * or "" for the first link.
 */
function mountValue(sensor: SensorData): string {
  if (sensor.site) return `site:${sensor.site}`;
  return sensor.link ? `link:${sensor.link}` : "";
}

/**
 * Mount a sensor on what the "mounted on" menu picked. `site` is the robot's site that the sensor is
 * on now, if any.
 */
function changeMount(sensor: SensorData, picked: string, site: RobotSite | undefined, links: RobotLink[]): void {
  // A name can have a ":" in it, so only the first one separates the kind from the name
  const [kind, ...nameParts] = picked.split(":");
  const name = nameParts.join(":");
  if (kind === "site") {
    sensor.site = name;
    delete sensor.link;
    delete sensor.pos_offset;
    delete sensor.euler_offset;
    return;
  }
  const wasOnSite = Boolean(sensor.site);
  delete sensor.site;
  sensor.link = name || null;
  const linkName = name || links[0]?.name;
  if (site && site.link === linkName) {
    // Moving off a site onto the site's own link keeps the sensor where it was
    Object.assign(sensor, siteOffsets(site));
  } else if (wasOnSite) {
    Object.assign(sensor, { pos_offset: [...NO_OFFSET], euler_offset: [...NO_OFFSET] });
  }
}

type SensorInspectorProps = Pick<InspectorProps, "spec" | "registry" | "preview" | "edit" | "onSelect"> & {
  name: string;
};

/** A sensor's type, mount, ray pattern and options. */
function SensorInspector({ spec, registry, preview, edit, onSelect, name }: SensorInspectorProps) {
  const sensor = spec.scene.sensors?.[name];
  if (!sensor) return <p className="muted inspector-empty">There's no sensor '{name}' any more.</p>;
  const path = `scene.sensors.${name}`;
  const info = registry?.sensors?.[sensor.type];
  const sensorTypes = new Set([...Object.keys(registry?.sensors ?? {}), sensor.type]);
  const references = countManagerRefs(spec.managers, `sensors.${name}`);

  const editSensor = (change: (draftSensor: SensorData) => void) =>
    edit((draft) => {
      change(draft.scene.sensors![name]);
    });

  // The pattern is an option too, but has a form of its own
  const { pattern: patternOption, ...otherOptions } = sensor.options ?? {};
  const pattern = isPlainObject(patternOption) ? patternOption : null;
  const { type: patternType, ...patternArgs } = pattern ?? {};
  const patternInfo = pattern ? registry?.patterns?.[String(patternType)] : undefined;
  const patternTypes = new Set(info?.patterns ?? []);
  if (pattern) patternTypes.add(String(patternType));
  const setPattern = (next: Record<string, unknown>) =>
    editSensor((draftSensor) => {
      draftSensor.options = { ...(draftSensor.options ?? {}), pattern: next };
    });
  const setOptions = (next: Record<string, unknown>) =>
    editSensor((draftSensor) => {
      draftSensor.options = pattern ? { ...next, pattern } : next;
    });

  const links = preview?.links ?? [];
  const sites = preview?.sites ?? [];
  const site = sites.find((candidate) => candidate.name === sensor.site);
  const mount = mountValue(sensor);
  const linkIsMissing = Boolean(sensor.link) && !links.some((link) => link.name === sensor.link);
  // Genesis applies an IMU's euler_offset in the world's frame, not the link's, so an IMU on a
  // turned site reads wrong. A quaternion whose w is 1 or -1 is no rotation.
  const siteIsTurned = site !== undefined && Math.abs(Math.abs(site.quat[0]) - 1) > NO_ROTATION_TOLERANCE;

  const rename = (to: string) => {
    const problem = nameProblem(to, Object.keys(spec.scene.sensors ?? {}));
    if (problem) return problem;
    edit((draft) => {
      draft.scene.sensors = renameKey(draft.scene.sensors ?? {}, name, to);
      draft.managers = renameRefs(draft.managers, `sensors.${name}`, `sensors.${to}`);
    });
    onSelect({ kind: "sensor", name: to });
    return null;
  };
  const remove = () => {
    const agreed =
      references === 0 ||
      confirm(`${references} argument${references > 1 ? "s" : ""} point to this sensor. Remove it anyway?`);
    if (!agreed) return;
    edit((draft) => {
      delete draft.scene.sensors![name];
    });
    onSelect(null);
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">sensor</span>
        <h2>{name}</h2>
        {info?.doc && <DocText text={info.doc} />}
        <p className="doc">
          {sensor.site
            ? "It sits where its site is in the robot's model."
            : "Drag it in the 3D view, or set its offset from the link here. Angles are in degrees."}
        </p>
      </header>
      <Problems path={path} />
      <Row label="name" hint={`Managers refer to it as sensors.${name}`}>
        <RenameInput value={name} onRename={rename} />
      </Row>
      <Row label="type">
        <select
          className="input"
          aria-label="Sensor type"
          value={sensor.type}
          onChange={(event) =>
            editSensor((draftSensor) => {
              draftSensor.type = event.target.value;
            })
          }
        >
          {[...sensorTypes].map((type) => (
            <option key={type}>{type}</option>
          ))}
        </select>
        {registry && !info && (
          <p className="bad small">Genesis has no sensor '{sensor.type}' that attaches to a link.</p>
        )}
      </Row>
      <Row label="mounted on" hint="A link, at an offset you set, or a site the robot's model marks">
        <select
          className="input"
          aria-label="Mounted on"
          value={mount}
          onChange={(event) => editSensor((draftSensor) => changeMount(draftSensor, event.target.value, site, links))}
        >
          <optgroup label="Links">
            {/* Offered only while no link is set, because the list below has the first link too */}
            {(!mount || !links.length) && (
              <option value="">the first link{links[0] ? ` (${links[0].name})` : ""}</option>
            )}
            {links.map((link) => (
              <option key={link.name} value={`link:${link.name}`}>
                {link.name}
              </option>
            ))}
            {linkIsMissing && <option value={mount}>{sensor.link}</option>}
          </optgroup>
          {(sites.length > 0 || sensor.site) && (
            <optgroup label="Sites">
              {sites.map((option) => (
                <option
                  key={option.name}
                  value={`site:${option.name}`}
                  disabled={!!option.problem}
                  title={option.problem ?? undefined}
                >
                  {option.name} (on {option.link ?? "an unnamed link"})
                </option>
              ))}
              {sensor.site && !site && <option value={mount}>{sensor.site}</option>}
            </optgroup>
          )}
        </select>
        {preview && sensor.site && !site && <p className="bad small">The robot has no site '{sensor.site}'.</p>}
        {sensor.type === "IMU" && siteIsTurned && (
          <p className="bad small">
            This site is turned on its link, and Genesis turns an IMU's readings in the world's frame rather than the
            link's, so they're wrong once the robot turns. Give the IMU a body of its own in the model instead.
          </p>
        )}
        <Problems path={`${path}.link`} />
        <Problems path={`${path}.site`} />
      </Row>
      {!sensor.site && (
        <>
          <Row label="pos_offset" hint="Metres, in the link's frame">
            <ValueField
              schema={vector(3)}
              value={sensor.pos_offset ?? NO_OFFSET}
              onChange={(offset) =>
                editSensor((draftSensor) => {
                  draftSensor.pos_offset = offset as number[];
                })
              }
              path={`${path}.pos_offset`}
            />
          </Row>
          <Row label="euler_offset" hint="Degrees: roll, pitch, yaw">
            <ValueField
              schema={vector(3)}
              value={sensor.euler_offset ?? NO_OFFSET}
              onChange={(offset) =>
                editSensor((draftSensor) => {
                  draftSensor.euler_offset = offset as number[];
                })
              }
              path={`${path}.euler_offset`}
            />
          </Row>
        </>
      )}
      {patternTypes.size > 0 && (
        <>
          <h4>Pattern</h4>
          <p className="doc">
            How its rays are laid out, in its own frame. The 3D view draws them, with a dot where each meets the ground.
          </p>
          <Row label="type">
            <select
              className="input"
              aria-label="Pattern type"
              value={String(patternType ?? "")}
              onChange={(event) => setPattern({ type: event.target.value })}
            >
              {!pattern && <option value="">Pick one…</option>}
              {[...patternTypes].map((type) => (
                <option key={type}>{type}</option>
              ))}
            </select>
          </Row>
          {pattern && patternInfo?.doc && <DocText text={patternInfo.doc} />}
          {pattern &&
            (patternInfo ? (
              <ParamsForm
                params={patternInfo.params}
                args={patternArgs}
                path={`${path}.options.pattern`}
                onChange={(args) => setPattern({ type: patternType, ...args })}
              />
            ) : (
              <ValueField
                schema={{ type: "object" }}
                value={patternArgs}
                onChange={(args) => setPattern({ type: patternType, ...(args as object) })}
                path={`${path}.options.pattern`}
              />
            ))}
        </>
      )}
      <h4>Options</h4>
      {info ? (
        <ParamsForm params={info.params} args={otherOptions} path={`${path}.options`} onChange={setOptions} />
      ) : (
        <ValueField
          schema={{ type: "object" }}
          value={otherOptions}
          onChange={(options) => setOptions(options as Record<string, unknown>)}
          path={`${path}.options`}
        />
      )}
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove {name}
        </button>
      </div>
    </div>
  );
}

type LinkInspectorProps = Pick<
  InspectorProps,
  "spec" | "registry" | "preview" | "posing" | "onSelect" | "onAddSensor"
> & { name: string };

/** A link's place in the robot, its joints, and the sites and sensors on it. */
function LinkInspector({ spec, registry, preview, posing, onSelect, onAddSensor, name }: LinkInspectorProps) {
  const link = preview?.links.find((candidate) => candidate.name === name);
  if (!link || !preview) return <p className="muted inspector-empty">Loading the robot…</p>;
  const parent = preview.links.find((candidate) => candidate.index === link.parent);
  const children = preview.links.filter((candidate) => candidate.parent === link.index);
  const joints = preview.joints.filter((joint) => joint.link === name);
  const poseJoints = movableJoints(preview).filter((joint) => joint.link === name);
  const sites = preview.sites.filter((site) => site.link === name);
  // A sensor on one of the link's sites is on the link too
  const isOnThisLink = (sensor: SensorData) =>
    sensor.site ? sites.some((site) => site.name === sensor.site) : sensor.link === name;
  const sensors = Object.entries(spec.scene.sensors ?? {}).filter(([, sensor]) => isOnThisLink(sensor));

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">link</span>
        <h2>{name}</h2>
      </header>
      <Row label="parent">
        {parent ? (
          <button className="linkish" onClick={() => onSelect({ kind: "link", name: parent.name })}>
            {parent.name}
          </button>
        ) : (
          <span className="muted">the root</span>
        )}
      </Row>
      {children.length > 0 && (
        <Row label="children">
          {children.map((child) => (
            <button key={child.name} className="linkish" onClick={() => onSelect({ kind: "link", name: child.name })}>
              {child.name}
            </button>
          ))}
        </Row>
      )}
      <Row label="position">
        <span className="mono">{formatVector(link.pos)}</span>
      </Row>
      {joints.map((joint) => (
        <Row key={joint.name} label="joint">
          <span className="mono">{joint.name}</span>{" "}
          <span className="muted">
            {joint.type}, dof {joint.dofs.join(", ")}
            {joint.limits.length === 1 && ` · ${formatLimit(joint.limits[0][0])} to ${formatLimit(joint.limits[0][1])}`}
          </span>
        </Row>
      ))}
      {poseJoints.length > 0 && (
        <>
          <h4>Pose</h4>
          <div className="joint-sliders">
            {poseJoints.map((joint) => (
              <JointSlider key={joint.name} joint={joint} posing={posing} />
            ))}
          </div>
          <p className="muted small">Save the whole pose from Pose, over the 3D view.</p>
        </>
      )}
      {sites.length > 0 && (
        <>
          <h4>Sites</h4>
          {sites.map((site) => (
            <button
              key={site.name}
              className="linkish block"
              onClick={() => onSelect({ kind: "site", name: site.name })}
            >
              {site.name}
            </button>
          ))}
        </>
      )}
      <h4>Sensors</h4>
      <SensorList sensors={sensors} onSelect={onSelect} />
      <SensorAdds mount={{ link: name }} registry={registry} onAddSensor={onAddSensor} />
    </div>
  );
}

type SiteInspectorProps = Pick<InspectorProps, "spec" | "registry" | "preview" | "onSelect" | "onAddSensor"> & {
  name: string;
};

/** Where an MJCF site is, and the sensors on it. */
function SiteInspector({ spec, registry, preview, onSelect, onAddSensor, name }: SiteInspectorProps) {
  if (!preview) return <p className="muted inspector-empty">Loading the robot…</p>;
  const site = preview.sites.find((candidate) => candidate.name === name);
  if (!site) return <p className="muted inspector-empty">The robot has no site '{name}' any more.</p>;
  const sensors = Object.entries(spec.scene.sensors ?? {}).filter(([, sensor]) => sensor.site === name);
  const { euler_offset: angles } = siteOffsets(site);
  const link = preview.links.find((candidate) => candidate.name === site.link);

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">site</span>
        <h2>{name}</h2>
        <p className="doc">A point the robot's model marks on a link. A sensor added here sits exactly where it is.</p>
      </header>
      <Row label="link">
        {link ? (
          <button className="linkish" onClick={() => onSelect({ kind: "link", name: link.name })}>
            {link.name}
          </button>
        ) : (
          <span className="muted">{site.link ?? "unnamed"}</span>
        )}
      </Row>
      <Row label="position" hint="Metres, from the link's origin">
        <span className="mono">{formatVector(site.pos)}</span>
      </Row>
      <Row label="rotation" hint="Degrees: roll, pitch, yaw">
        <span className="mono">{angles.join(", ")}</span>
      </Row>
      <h4>Sensors</h4>
      {site.problem ? (
        <p className="bad small">{site.problem}</p>
      ) : (
        <>
          <SensorList sensors={sensors} onSelect={onSelect} />
          <SensorAdds mount={{ site: name }} registry={registry} onAddSensor={onAddSensor} />
        </>
      )}
    </div>
  );
}

interface SensorListProps {
  /** The sensors to list, with their names */
  sensors: [string, SensorData][];
  onSelect: InspectorProps["onSelect"];
}

function SensorList({ sensors, onSelect }: SensorListProps) {
  return sensors.map(([name, sensor]) => (
    <button key={name} className="linkish block" onClick={() => onSelect({ kind: "sensor", name })}>
      {name} <span className="muted">{sensor.type}</span>
    </button>
  ));
}

/** Buttons for the sensors most often added, and a list of the rest. */
function SensorAdds({
  mount,
  registry,
  onAddSensor,
}: Pick<InspectorProps, "registry" | "onAddSensor"> & { mount: Mount }) {
  return (
    <div className="sensor-adds">
      {QUICK_SENSORS.map((type) => (
        <button key={type} className="button secondary" onClick={() => onAddSensor(mount, type)}>
          + {type}
        </button>
      ))}
      {registry?.sensors && (
        <select
          className="input add-sensor"
          value=""
          onChange={(event) => {
            const type = event.target.value;
            if (type) onAddSensor(mount, type);
          }}
          aria-label="Add another sensor"
        >
          <option value="">+ Another…</option>
          {Object.entries(registry.sensors)
            .filter(([type]) => !QUICK_SENSORS.includes(type))
            .map(([type, info]) => (
              <option key={type} value={type} title={aboutOf(info.doc)}>
                {type}
              </option>
            ))}
        </select>
      )}
    </div>
  );
}
