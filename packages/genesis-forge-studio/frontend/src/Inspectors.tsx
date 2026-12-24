// The inspector: the settings of what's selected, whether a manager, an item, a sensor or a link
import { Fragment } from "react";
import type { ManagerData, Registry, RobotPreview, SensorData, SpecData } from "./api";
import { movableJoints } from "./pose";
import { JointSlider, Posing } from "./PosePanel";
import { Mount, QUICK_SENSORS, Selection, siteOffsets, ViewHandle } from "./RobotView";
import { DocText, RenameInput, Row } from "./inputs";
import { ItemEditor, ParamsForm, Problems, ValueField } from "./SchemaForm";
import { JointInspector, jointsOf, perJointParams } from "./JointTable";
import {
  aboutOf,
  countRefs,
  isPlainObject,
  managerIdProblem,
  managerPath,
  nameProblem,
  renameRefs,
  vector,
} from "./spec";
import { managerTitle } from "./Outline";
import { ObjectInspector } from "./ObjectInspector";
import { SceneInspector } from "./SceneInspector";
import { itemGroupOf, itemGroupsOf, itemNoun } from "./items";
import type { SpecEdit } from "./useSpecHistory";

/**
 * Whether a manager's page is a table of joints: one that drives them, or an action manager with
 * settings per joint.
 */
export function hasJointPage(manager: ManagerData | undefined, registry: Registry | null) {
  const info = manager && registry?.managers[manager.class];
  if (!info) return false;
  return info.kinds.includes("ActuatorManager") || (info.type === "action" && perJointParams(info.params).length > 0);
}

export interface InspectorProps {
  /** The 3D view's camera, for looking through the spec's and taking its place from the view */
  view: React.MutableRefObject<ViewHandle | null>;
  experimentId: string;
  spec: SpecData;
  registry: Registry | null;
  preview: RobotPreview | null;
  posing: Posing;
  selection: Selection;
  onSelect: (s: Selection) => void;
  edit: SpecEdit;
  onAddSensor: (mount: Mount, type: string) => void;
  /** A param the page in the middle edits already, like a command manager's range, which its
   *  own settings leave out so there's one place to change it */
  drawn?: string;
}

export function Inspector(props: InspectorProps) {
  const { selection } = props;
  if (!selection)
    return <p className="muted inspector-empty">Pick something on the left, or a link or site of the robot.</p>;
  switch (selection.kind) {
    case "manager": {
      if (!selection.item) return <ManagerInspector {...props} id={selection.id} />;
      const index = props.spec.managers.findIndex((m) => m.id === selection.id);
      const manager = props.spec.managers[index];
      if (!hasJointPage(manager, props.registry))
        return <ItemInspector {...props} id={selection.id} item={selection.item} />;
      return (
        <JointInspector
          manager={manager}
          params={props.registry?.managers[manager.class]?.params ?? {}}
          joints={props.preview ? jointsOf(manager, props.spec, props.registry, movableJoints(props.preview)) : null}
          joint={selection.item}
          title={managerTitle(props.spec, props.registry, manager).title}
          onBack={() => props.onSelect({ kind: "manager", id: manager.id })}
          onChange={(args) =>
            props.edit((d) => {
              d.managers[index].args = args;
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

function ManagerInspector({ spec, registry, edit, onSelect, id, drawn }: InspectorProps & { id: string }) {
  const index = spec.managers.findIndex((m) => m.id === id);
  const manager = spec.managers[index];
  if (!manager) return <p className="muted inspector-empty">There's no manager '{id}' any more.</p>;
  const info = registry?.managers[manager.class];
  const path = managerPath(index, manager.id);
  // Its items are the tables in the middle of the page
  const onPage = new Set([...itemGroupsOf(manager, registry).map((g) => g.param), ...(drawn ? [drawn] : [])]);
  const params = Object.fromEntries(Object.entries(info?.params ?? {}).filter(([name]) => !onPage.has(name)));
  const rest = Object.fromEntries(Object.entries(manager.args).filter(([name]) => !onPage.has(name)));
  const references = spec.managers.reduce((n, m) => n + (m.id === id ? 0 : countRefs(m.args, id)), 0);
  const referrers = spec.managers.filter((m) => m.id !== id && countRefs(m.args, id) > 0);

  const rename = (to: string) => {
    const problem = managerIdProblem(
      to,
      spec.managers.map((m) => m.id),
    );
    if (problem) return problem;
    edit((d) => {
      d.managers = renameRefs(d.managers, id, to);
      d.managers[index].id = to;
    });
    onSelect({ kind: "manager", id: to });
    return null;
  };
  const remove = () => {
    if (
      references &&
      !confirm(
        `${references} argument${references > 1 ? "s" : ""} of other managers point to '${id}', and will be left pointing at nothing. Remove it anyway?`,
      )
    )
      return;
    edit((d) => {
      d.managers.splice(index, 1);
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
            {referrers.map((m, i) => (
              <Fragment key={m.id}>
                {i > 0 && ", "}
                <button className="link-button" onClick={() => onSelect({ kind: "manager", id: m.id })}>
                  {m.id}
                </button>
              </Fragment>
            ))}
          </span>
        )}
      </Row>
      {/* ParamsForm shows these problems. Show them here only when the class isn't in the catalog. */}
      {!info && <Problems path={path} />}
      {info ? (
        <ParamsForm
          params={params}
          args={rest}
          path={path}
          onChange={(args) =>
            edit((d) => {
              // What's on the page is edited there, so it's kept as it is
              const kept = Object.entries(manager.args).filter(([name]) => onPage.has(name));
              d.managers[index].args = { ...args, ...Object.fromEntries(kept) };
            })
          }
        />
      ) : registry ? (
        <p className="bad">'{manager.class}' isn't a manager the catalog knows. Add its module under Your code.</p>
      ) : (
        <p className="muted">Reading the catalog…</p>
      )}
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove {manager.id}
        </button>
      </div>
    </div>
  );
}

/** One item of a manager, like a reward, picked in the table beside it. */
function ItemInspector({
  spec,
  registry,
  edit,
  onSelect,
  id,
  item: key,
}: InspectorProps & { id: string; item: string }) {
  const index = spec.managers.findIndex((m) => m.id === id);
  const manager = spec.managers[index];
  const items = itemGroupOf(manager, registry, key);
  const held = items ? manager?.args[items.param] : undefined;
  const all = isPlainObject(held) ? held : null;
  if (!manager || !items || !all || !(key in all)) {
    return (
      <p className="muted inspector-empty">
        There's no '{key}' in {id} any more.
      </p>
    );
  }
  const path = `${managerPath(index, manager.id)}.${items.param}.${key}`;
  const setAll = (next: Record<string, unknown>) =>
    edit((d) => {
      d.managers[index].args[items.param] = next;
    });
  // Rename the item without moving its row
  const rename = (to: string) => {
    if (!to || to === key || to in all) return `'${to}' is already taken.`;
    setAll(Object.fromEntries(Object.entries(all).map(([k, v]) => [k === key ? to : k, v])));
    onSelect({ kind: "manager", id, item: to });
    return null;
  };
  const remove = () => {
    const { [key]: _, ...rest } = all;
    setAll(rest);
    onSelect({ kind: "manager", id });
  };
  const noun = itemNoun(items.item.title ?? "item");

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <button className="link-button crumb" onClick={() => onSelect({ kind: "manager", id })}>
          {managerTitle(spec, registry, manager).title} ›
        </button>
        <h2>{key}</h2>
      </header>
      <ItemEditor
        name={key}
        item={items.item}
        value={all[key]}
        path={path}
        onChange={(next) => setAll({ ...all, [key]: next })}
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

function SensorInspector({ spec, registry, preview, edit, onSelect, name }: InspectorProps & { name: string }) {
  const sensor = spec.scene.sensors?.[name];
  if (!sensor) return <p className="muted inspector-empty">There's no sensor '{name}' any more.</p>;
  const path = `scene.sensors.${name}`;
  const set = (change: (s: SensorData) => void) =>
    edit((d) => {
      change(d.scene.sensors![name]);
    });
  const options = sensor.options ?? {};
  const pattern = isPlainObject(options.pattern) ? options.pattern : null;
  const { pattern: _, ...otherOptions } = options;
  const info = registry?.sensors?.[sensor.type];
  // A sensor casts rays when its options take a pattern, or already have one
  const patterns = info?.patterns ?? [];
  const patternInfo = pattern ? registry?.patterns?.[String(pattern.type)] : undefined;
  const { type: __, ...patternArgs } = pattern ?? {};
  const setPattern = (next: Record<string, unknown>) =>
    set((s) => void (s.options = { ...(s.options ?? {}), pattern: next }));
  const setOptions = (next: Record<string, unknown>) =>
    set((s) => void (s.options = pattern ? { ...next, pattern } : next));
  const refs = spec.managers.reduce((n, m) => n + countRefs(m.args, `sensors.${name}`), 0);
  const sites = preview?.sites ?? [];
  const site = sites.find((s) => s.name === sensor.site);
  // One dropdown picks a link or a site. Its value is "link:<name>", "site:<name>", or "" for
  // the first link.
  const mount = sensor.site ? `site:${sensor.site}` : sensor.link ? `link:${sensor.link}` : "";
  const links = preview?.links ?? [];
  const setMount = (to: string) =>
    set((s) => {
      const [kind, ...rest] = to.split(":");
      const target = rest.join(":");
      if (kind === "site") {
        s.site = target;
        delete s.link;
        delete s.pos_offset;
        delete s.euler_offset;
        return;
      }
      // Moving off a site onto its own link keeps the sensor where it was
      const offsets =
        site && site.link === (target || links[0]?.name)
          ? siteOffsets(site)
          : s.site
            ? { pos_offset: [0, 0, 0], euler_offset: [0, 0, 0] }
            : {};
      delete s.site;
      Object.assign(s, { link: target || null, ...offsets });
    });
  // Genesis applies an IMU's euler_offset in the world's frame, not the link's
  const turned = site && Math.abs(Math.abs(site.quat[0]) - 1) > 1e-6;

  const rename = (to: string) => {
    const problem = nameProblem(to, Object.keys(spec.scene.sensors ?? {}));
    if (problem) return problem;
    edit((d) => {
      d.scene.sensors = Object.fromEntries(
        Object.entries(d.scene.sensors ?? {}).map(([k, v]) => [k === name ? to : k, v]),
      );
      d.managers = renameRefs(d.managers, `sensors.${name}`, `sensors.${to}`);
    });
    onSelect({ kind: "sensor", name: to });
    return null;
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
        <select className="input" value={sensor.type} onChange={(e) => set((s) => void (s.type = e.target.value))}>
          {[...new Set([...Object.keys(registry?.sensors ?? {}), sensor.type])].map((t) => (
            <option key={t}>{t}</option>
          ))}
        </select>
        {registry && !info && (
          <p className="bad small">Genesis has no sensor '{sensor.type}' that attaches to a link.</p>
        )}
      </Row>
      <Row label="mounted on" hint="A link, at an offset you set, or a site the robot's model marks">
        <select className="input" value={mount} onChange={(e) => setMount(e.target.value)}>
          <optgroup label="Links">
            {/* Only while it's unset, since the first link is listed by name too */}
            {(!mount || !links.length) && (
              <option value="">the first link{links[0] ? ` (${links[0].name})` : ""}</option>
            )}
            {links.map((l) => (
              <option key={l.name} value={`link:${l.name}`}>
                {l.name}
              </option>
            ))}
            {sensor.link && !links.some((l) => l.name === sensor.link) && <option value={mount}>{sensor.link}</option>}
          </optgroup>
          {(sites.length > 0 || sensor.site) && (
            <optgroup label="Sites">
              {sites.map((s) => (
                <option key={s.name} value={`site:${s.name}`} disabled={!!s.problem} title={s.problem ?? undefined}>
                  {s.name} (on {s.link ?? "an unnamed link"})
                </option>
              ))}
              {sensor.site && !site && <option value={mount}>{sensor.site}</option>}
            </optgroup>
          )}
        </select>
        {preview && sensor.site && !site && <p className="bad small">The robot has no site '{sensor.site}'.</p>}
        {sensor.type === "IMU" && turned && (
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
              value={sensor.pos_offset ?? [0, 0, 0]}
              onChange={(v) => set((s) => void (s.pos_offset = v as number[]))}
              path={`${path}.pos_offset`}
            />
          </Row>
          <Row label="euler_offset" hint="Degrees: roll, pitch, yaw">
            <ValueField
              schema={vector(3)}
              value={sensor.euler_offset ?? [0, 0, 0]}
              onChange={(v) => set((s) => void (s.euler_offset = v as number[]))}
              path={`${path}.euler_offset`}
            />
          </Row>
        </>
      )}
      {(patterns.length > 0 || pattern) && (
        <>
          <h4>Pattern</h4>
          <p className="doc">
            How its rays are laid out, in its own frame. The 3D view draws them, with a dot where each meets the ground.
          </p>
          <Row label="type">
            <select
              className="input"
              value={String(pattern?.type ?? "")}
              onChange={(e) => setPattern({ type: e.target.value })}
            >
              {!pattern && <option value="">Pick one…</option>}
              {[...new Set([...patterns, ...(pattern ? [String(pattern.type)] : [])])].map((t) => (
                <option key={t}>{t}</option>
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
                onChange={(args) => setPattern({ type: pattern.type, ...args })}
              />
            ) : (
              <ValueField
                schema={{ type: "object" }}
                value={patternArgs}
                onChange={(v) => setPattern({ type: pattern.type, ...(v as object) })}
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
          onChange={(v) => setOptions(v as Record<string, unknown>)}
          path={`${path}.options`}
        />
      )}
      <div className="inspector-foot">
        <button
          className="button danger"
          onClick={() => {
            if (refs && !confirm(`${refs} argument${refs > 1 ? "s" : ""} point to this sensor. Remove it anyway?`))
              return;
            edit((d) => {
              delete d.scene.sensors![name];
            });
            onSelect(null);
          }}
        >
          Remove {name}
        </button>
      </div>
    </div>
  );
}

function LinkInspector({
  spec,
  registry,
  preview,
  posing,
  onSelect,
  onAddSensor,
  name,
}: InspectorProps & { name: string }) {
  const link = preview?.links.find((l) => l.name === name);
  if (!link || !preview) return <p className="muted inspector-empty">Loading the robot…</p>;
  const parent = preview.links.find((l) => l.index === link.parent);
  const joints = preview.joints.filter((j) => j.link === name);
  const movable = movableJoints(preview).filter((j) => j.link === name);
  const children = preview.links.filter((l) => l.parent === link.index);
  const sites = preview.sites.filter((s) => s.link === name);
  const sensors = Object.entries(spec.scene.sensors ?? {}).filter(([, s]) =>
    s.site ? sites.some((site) => site.name === s.site) : s.link === name,
  );
  const fmt = (v: number | null) => (v === null ? "∞" : v.toFixed(3));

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
          {children.map((c) => (
            <button key={c.name} className="linkish" onClick={() => onSelect({ kind: "link", name: c.name })}>
              {c.name}
            </button>
          ))}
        </Row>
      )}
      <Row label="position">
        <span className="mono">{link.pos.map((v) => v.toFixed(3)).join(", ")}</span>
      </Row>
      {joints.map((j) => (
        <Row key={j.name} label="joint">
          <span className="mono">{j.name}</span>{" "}
          <span className="muted">
            {j.type}, dof {j.dofs.join(", ")}
            {j.limits.length === 1 && ` · ${fmt(j.limits[0][0])} to ${fmt(j.limits[0][1])}`}
          </span>
        </Row>
      ))}
      {movable.length > 0 && (
        <>
          <h4>Pose</h4>
          <div className="joint-sliders">
            {movable.map((j) => (
              <JointSlider key={j.name} joint={j} posing={posing} />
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

function SiteInspector({ spec, registry, preview, onSelect, onAddSensor, name }: InspectorProps & { name: string }) {
  if (!preview) return <p className="muted inspector-empty">Loading the robot…</p>;
  const site = preview.sites.find((s) => s.name === name);
  if (!site) return <p className="muted inspector-empty">The robot has no site '{name}' any more.</p>;
  const sensors = Object.entries(spec.scene.sensors ?? {}).filter(([, s]) => s.site === name);
  const { euler_offset } = siteOffsets(site);

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">site</span>
        <h2>{name}</h2>
        <p className="doc">A point the robot's model marks on a link. A sensor added here sits exactly where it is.</p>
      </header>
      <Row label="link">
        {site.link && preview.links.some((l) => l.name === site.link) ? (
          <button className="linkish" onClick={() => onSelect({ kind: "link", name: site.link! })}>
            {site.link}
          </button>
        ) : (
          <span className="muted">{site.link ?? "unnamed"}</span>
        )}
      </Row>
      <Row label="position" hint="Metres, from the link's origin">
        <span className="mono">{site.pos.map((v) => v.toFixed(3)).join(", ")}</span>
      </Row>
      <Row label="rotation" hint="Degrees: roll, pitch, yaw">
        <span className="mono">{euler_offset.join(", ")}</span>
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

function SensorList({ sensors, onSelect }: Pick<InspectorProps, "onSelect"> & { sensors: [string, SensorData][] }) {
  return sensors.map(([sensorName, s]) => (
    <button key={sensorName} className="linkish block" onClick={() => onSelect({ kind: "sensor", name: sensorName })}>
      {sensorName} <span className="muted">{s.type}</span>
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
          onChange={(e) => e.target.value && onAddSensor(mount, e.target.value)}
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
