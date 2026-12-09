// The inspector: the settings of what's selected, whether a manager, an item, a sensor or a link
import { Fragment } from "react";
import type { ManagerData, Registry, RobotPreview, SensorData, SpecData } from "./api";
import { movableJoints } from "./pose";
import { JointSlider, Posing } from "./PosePanel";
import { QUICK_SENSORS, Selection, ViewHandle } from "./RobotView";
import { DocText, RenameInput, Row } from "./inputs";
import { ItemEditor, ParamsForm, Problems, ValueField } from "./SchemaForm";
import { JointInspector, jointsOf, perJointParams } from "./JointTable";
import { aboutOf, countRefs, isPlainObject, managerPath, renameRefs, vector } from "./spec";
import { managerTitle } from "./Outline";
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
  onAddSensor: (link: string, type: string) => void;
  /** A param the page in the middle edits already, like a command manager's range, which its
   *  own settings leave out so there's one place to change it */
  drawn?: string;
}

export function Inspector(props: InspectorProps) {
  const { selection } = props;
  if (!selection) return <p className="muted inspector-empty">Pick something on the left, or a link of the robot.</p>;
  switch (selection.kind) {
    case "manager": {
      if (!selection.item) return <ManagerInspector {...props} id={selection.id} />;
      const index = props.spec.managers.findIndex((m) => m.id === selection.id);
      const manager = props.spec.managers[index];
      if (!hasJointPage(manager, props.registry)) return <ItemInspector {...props} id={selection.id} item={selection.item} />;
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
    case "link":
      return <LinkInspector {...props} name={selection.name} />;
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
    if (!to || to === id || spec.managers.some((m) => m.id === to)) return false;
    edit((d) => {
      d.managers = renameRefs(d.managers, id, to);
      d.managers[index].id = to;
    });
    onSelect({ kind: "manager", id: to });
    return true;
  };
  const remove = () => {
    if (references && !confirm(`${references} argument${references > 1 ? "s" : ""} of other managers point to '${id}', and will be left pointing at nothing. Remove it anyway?`)) return;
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
      {/* ParamsForm lists them itself, so only without one, for a class the catalog lacks */}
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
function ItemInspector({ spec, registry, edit, onSelect, id, item: key }: InspectorProps & { id: string; item: string }) {
  const index = spec.managers.findIndex((m) => m.id === id);
  const manager = spec.managers[index];
  const items = itemGroupOf(manager, registry, key);
  const held = items ? manager?.args[items.param] : undefined;
  const all = isPlainObject(held) ? held : null;
  if (!manager || !items || !all || !(key in all)) {
    return <p className="muted inspector-empty">There's no '{key}' in {id} any more.</p>;
  }
  const path = `${managerPath(index, manager.id)}.${items.param}.${key}`;
  const setAll = (next: Record<string, unknown>) =>
    edit((d) => {
      d.managers[index].args[items.param] = next;
    });
  // Renamed in place, so it keeps its row
  const rename = (to: string) => {
    if (!to || to === key || to in all) return false;
    setAll(Object.fromEntries(Object.entries(all).map(([k, v]) => [k === key ? to : k, v])));
    onSelect({ kind: "manager", id, item: to });
    return true;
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
        withSection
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
  const setPattern = (next: Record<string, unknown>) => set((s) => void (s.options = { ...(s.options ?? {}), pattern: next }));
  const setOptions = (next: Record<string, unknown>) => set((s) => void (s.options = pattern ? { ...next, pattern } : next));
  const refs = spec.managers.reduce((n, m) => n + countRefs(m.args, `sensors.${name}`), 0);

  const rename = (to: string) => {
    if (!to || to === name || to in (spec.scene.sensors ?? {})) return false;
    edit((d) => {
      d.scene.sensors = Object.fromEntries(Object.entries(d.scene.sensors ?? {}).map(([k, v]) => [k === name ? to : k, v]));
      d.managers = renameRefs(d.managers, `sensors.${name}`, `sensors.${to}`);
    });
    onSelect({ kind: "sensor", name: to });
    return true;
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">sensor</span>
        <h2>{name}</h2>
        {info?.doc && <DocText text={info.doc} />}
        <p className="doc">Drag it in the 3D view, or set its offset from the link here. Angles are in degrees.</p>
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
        {registry && !info && <p className="bad small">Genesis has no sensor '{sensor.type}' that attaches to a link.</p>}
      </Row>
      <Row label="link">
        <select className="input" value={sensor.link ?? ""} onChange={(e) => set((s) => void (s.link = e.target.value || null))}>
          <option value="">the first link</option>
          {(preview?.links ?? []).map((l) => (
            <option key={l.name}>{l.name}</option>
          ))}
          {sensor.link && !preview?.links.some((l) => l.name === sensor.link) && <option>{sensor.link}</option>}
        </select>
        <Problems path={`${path}.link`} />
      </Row>
      <Row label="pos_offset" hint="Metres, in the link's frame">
        <ValueField schema={vector(3)} value={sensor.pos_offset ?? [0, 0, 0]} onChange={(v) => set((s) => void (s.pos_offset = v as number[]))} path={`${path}.pos_offset`} />
      </Row>
      <Row label="euler_offset" hint="Degrees: roll, pitch, yaw">
        <ValueField schema={vector(3)} value={sensor.euler_offset ?? [0, 0, 0]} onChange={(v) => set((s) => void (s.euler_offset = v as number[]))} path={`${path}.euler_offset`} />
      </Row>
      {(patterns.length > 0 || pattern) && (
        <>
          <h4>Pattern</h4>
          <p className="doc">How its rays are laid out, in its own frame. The 3D view draws them, with a dot where each meets the ground.</p>
          <Row label="type">
            <select className="input" value={String(pattern?.type ?? "")} onChange={(e) => setPattern({ type: e.target.value })}>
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
              <ValueField schema={{ type: "object" }} value={patternArgs} onChange={(v) => setPattern({ type: pattern.type, ...(v as object) })} path={`${path}.options.pattern`} />
            ))}
        </>
      )}
      <h4>Options</h4>
      {info ? (
        <ParamsForm params={info.params} args={otherOptions} path={`${path}.options`} onChange={setOptions} />
      ) : (
        <ValueField schema={{ type: "object" }} value={otherOptions} onChange={(v) => setOptions(v as Record<string, unknown>)} path={`${path}.options`} />
      )}
      <div className="inspector-foot">
        <button
          className="button danger"
          onClick={() => {
            if (refs && !confirm(`${refs} argument${refs > 1 ? "s" : ""} point to this sensor. Remove it anyway?`)) return;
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

function LinkInspector({ spec, registry, preview, posing, onSelect, onAddSensor, name }: InspectorProps & { name: string }) {
  const link = preview?.links.find((l) => l.name === name);
  if (!link || !preview) return <p className="muted inspector-empty">Loading the robot…</p>;
  const parent = preview.links.find((l) => l.index === link.parent);
  const joints = preview.joints.filter((j) => j.link === name);
  const movable = movableJoints(preview).filter((j) => j.link === name);
  const children = preview.links.filter((l) => l.parent === link.index);
  const sensors = Object.entries(spec.scene.sensors ?? {}).filter(([, s]) => s.link === name);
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
      <h4>Sensors</h4>
      {sensors.map(([sensorName, s]) => (
        <button key={sensorName} className="linkish block" onClick={() => onSelect({ kind: "sensor", name: sensorName })}>
          {sensorName} <span className="muted">{s.type}</span>
        </button>
      ))}
      <div className="sensor-adds">
        {QUICK_SENSORS.map((type) => (
          <button key={type} className="button secondary" onClick={() => onAddSensor(name, type)}>
            + {type}
          </button>
        ))}
        {registry?.sensors && (
          <select className="input add-sensor" value="" onChange={(e) => e.target.value && onAddSensor(name, e.target.value)} aria-label="Add another sensor">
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
    </div>
  );
}
