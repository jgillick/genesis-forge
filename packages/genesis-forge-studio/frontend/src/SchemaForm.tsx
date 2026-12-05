// Forms for a spec's values, drawn from the JSON Schema the registry reads off the code
import { createContext, Fragment, ReactNode, useContext, useEffect, useState } from "react";
import type { ParamInfo, Registry, Schema, SpecProblem } from "./api";
import {
  defaultFor,
  exactPattern,
  fitsCategory,
  fitsRef,
  fullMatch,
  groupBy,
  groupPatterns,
  humanize,
  isPlainObject,
  matches,
  problemsAt,
  RefTarget,
  tagOf,
  variantLabel,
} from "./spec";
import { CodeRequest, FUNCTION_KINDS } from "./templates";

export interface FormContextValue {
  registry: Registry | null;
  targets: RefTarget[];
  problems: SpecProblem[];
  /** Your own modules next to the spec, and opening one in the code editor */
  code?: { modules: string[]; open: (request: CodeRequest) => void };
  /** The robot's movable joints and its links by name, for picking them rather than typing */
  names?: { joint: string[]; link: string[] };
  /** Show these joints or links on the robot, while a field naming them is hovered or in use */
  pointAt?: (how: "hover" | "focus", target: NameTarget | null) => void;
}

/** Joints or links, by the patterns a field names them with. */
export interface NameTarget {
  kind: "joint" | "link";
  patterns: string[];
}

/**
 * Handlers that show a field's joints or links on the robot while the field is hovered, or
 * while something in it has focus, so a pattern's joints can be seen as it's written.
 */
export function pointing(pointAt: FormContextValue["pointAt"], target: NameTarget) {
  return {
    onMouseEnter: () => pointAt?.("hover", target),
    onMouseLeave: () => pointAt?.("hover", null),
    onFocus: () => pointAt?.("focus", target),
    onBlur: () => pointAt?.("focus", null),
  };
}

export const FormContext = createContext<FormContextValue>({ registry: null, targets: [], problems: [] });

// Picking it in a function's list opens the editor on a new one instead
const WRITE_YOUR_OWN = "__write__";
// Up to this many settings left unset are shown, dimmed; past it they're tucked away
const UNSET_SHOWN = 8;

/** Whether a schema is a dict of items that each hold a function, like rewards or observations. */
const isFnMap = (schema: Schema) =>
  schema.type === "object" &&
  typeof schema.additionalProperties === "object" &&
  Boolean(schema.additionalProperties.properties?.fn?.["x-fn"]);
// Settings nearly never changed, which only crowd the form: left out of it, though a spec that
// sets them keeps what it sets
const NOT_SHOWN = new Set(["logging_enabled", "logging_tag"]);
// Arguments that are the alternative to a manager, which gives the same thing
const REPLACED_BY: Record<string, string[]> = {
  entity: ["entity_manager", "actuator_manager"],
  dofs_idx: ["actuator_manager"],
};
// An observation's description and units aren't read by anything yet
const UNUSED_ITEM_SETTINGS: Record<string, string[]> = { ObservationConfig: ["description", "units"] };

interface FieldProps {
  schema: Schema;
  value: unknown;
  onChange: (value: unknown) => void;
  /** Where the server reports this value's problems, like "managers[2] (actions).scale" */
  path: string;
}

/** The field for a value, by its schema; tagged values get theirs whatever the schema says. */
export function ValueField({ schema, value, onChange, path }: FieldProps) {
  const tag = tagOf(value);
  // Joints and links are picked from the robot's, by the argument's name, which is all that
  // says a list of strings holds them
  const names = /(^|\.)(joint_names|actuator_joints)$/.test(path) ? "joint" : /(^|\.)links?_names$/.test(path) ? "link" : null;
  if (names && (schema.anyOf ?? [schema]).some((v) => v.type === "array" && v.items?.type === "string")) {
    const nullable = Boolean(schema.anyOf?.some((v) => v.type === "null"));
    return <NamesField kind={names} value={value} onChange={onChange} nullable={nullable} />;
  }
  // A number, maybe with noise, or a range, for every joint or one per joint
  const shape = perNameShape(schema);
  if (shape?.perName && (shape.cell === "range" || !Array.isArray(value))) return <PerNameValues cell={shape.cell} value={value} onChange={onChange} />;
  if (shape?.cell === "noisy" && !Array.isArray(value)) return <NoisyNumber value={value} onChange={onChange} />;
  if (schema.anyOf && schema.anyOf.length > 1) return <AnyOfField {...{ schema, value, onChange, path }} />;
  if (schema.anyOf?.length === 1) return <ValueField schema={schema.anyOf[0]} {...{ value, onChange, path }} />;
  if (tag === "$ref" || schema["x-ref"]) {
    return <RefField allowed={schema["x-ref"] ?? []} value={value} onChange={onChange} />;
  }
  if (tag === "$fn" || tag === "$code" || schema["x-fn"]) {
    return <FnField category={schema["x-fn"] ?? "any"} {...{ value, onChange, path }} />;
  }
  if (tag === "$obj" || schema["x-obj"]) {
    return <ObjField name={schema["x-obj"]} {...{ value, onChange, path }} />;
  }
  if (tag === "$tensor" || schema["x-tensor"]) return <TensorField value={value} onChange={onChange} />;
  if (schema.enum) {
    return (
      <select
        className="input"
        value={JSON.stringify(value)}
        onChange={(e) => onChange(JSON.parse(e.target.value))}
      >
        {schema.enum.map((option) => (
          <option key={JSON.stringify(option)} value={JSON.stringify(option)}>
            {String(option)}
          </option>
        ))}
      </select>
    );
  }
  switch (schema.type) {
    case "number":
    case "integer":
      // A time step reads more easily as a rate too
      return <NumberInput value={value} onChange={onChange} integer={schema.type === "integer"} hertz={/(^|\.)dt$/.test(path)} />;
    case "string":
      return (
        <input className="input" value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} />
      );
    case "boolean":
      return (
        <label className="toggle">
          <input type="checkbox" checked={Boolean(value)} onChange={(e) => onChange(e.target.checked)} />
          {value ? "yes" : "no"}
        </label>
      );
    case "null":
      return <span className="muted">none</span>;
    case "array":
      if (schema.prefixItems) return <TupleField items={schema.prefixItems} {...{ value, onChange, path }} />;
      return <ListField item={schema.items ?? {}} {...{ value, onChange, path }} />;
    case "object":
      if (schema.properties) return <ObjectField {...{ schema, value, onChange, path }} />;
      return (
        <MapField
          item={typeof schema.additionalProperties === "object" ? schema.additionalProperties : {}}
          {...{ value, onChange, path }}
        />
      );
    default:
      return <AnyInput value={value} onChange={onChange} />;
  }
}

/** The problems the server found at exactly this path. */
export function Problems({ path }: { path: string }) {
  const { problems } = useContext(FormContext);
  const here = problemsAt(problems, path);
  if (!here.length) return null;
  return (
    <ul className="field-problems">
      {here.map((p, i) => (
        <li key={i}>{p.message}</li>
      ))}
    </ul>
  );
}

/**
 * The arguments of a class: one row each, those left out showing their default until set.
 * Arguments the class doesn't take are shown too, so they can be removed.
 */
export function ParamsForm({
  params,
  args,
  onChange,
  path,
  restTitle,
}: {
  params: Record<string, ParamInfo>;
  args: Record<string, unknown>;
  onChange: (args: Record<string, unknown>) => void;
  path: string;
  /** Put lists of functions first, and the other settings after them under this heading */
  restTitle?: string;
}) {
  const { registry, targets, problems } = useContext(FormContext);
  // A class with many settings left at their default has those tucked away, as they're rarely
  // what's being looked for; with a few, they're shown dimmed, as a reminder of what's there
  const [more, setMore] = useState(false);
  const set = (name: string, value: unknown) => onChange({ ...args, [name]: value });
  const unset = (name: string) => {
    const { [name]: _, ...rest } = args;
    onChange(rest);
  };
  const unknown = Object.keys(args).filter((name) => !(name in params));
  // An entity, or a DOF index, is only needed where no manager was given for it; with a
  // manager on offer, that's the one to pick, so the other is shown only once it's set
  const replaced = (name: string) => REPLACED_BY[name]?.some((by) => by in params) && !(name in args);
  const listed = Object.entries(params).filter(([name]) => !NOT_SHOWN.has(name) && !replaced(name));
  const entries = restTitle
    ? [...listed.filter(([, p]) => isFnMap(p.schema)), ...listed.filter(([, p]) => !isFnMap(p.schema))]
    : listed;
  const shown = (name: string, param: ParamInfo) =>
    name in args || param.required || problems.some((p) => p.where.startsWith(`${path}.${name}`));
  const unsetCount = entries.filter(([name, param]) => !shown(name, param)).length;
  const hidden = unsetCount > UNSET_SHOWN ? unsetCount : 0;
  const visible = more || !hidden ? entries : entries.filter(([name, param]) => shown(name, param));

  return (
    <div className="params">
      <Problems path={path} />
      {visible.map(([name, param], i) => {
        const present = name in args;
        // Where the list of functions ends and what applies to all of them begins
        const heading =
          restTitle && i > 0 && !isFnMap(param.schema) && isFnMap(visible[i - 1][1].schema);
        return (
          <Fragment key={name}>
          {heading && <h4 className="params-heading">{restTitle}</h4>}
          <div className={`param${present ? "" : " unset"}`}>
            <div className={`param-name${param.doc ? " documented" : ""}`} title={param.doc ? `${name}: ${param.doc}` : name}>
              <span>{humanize(name)}</span>
              {param.required && <span className="required" title="Required">*</span>}
            </div>
            <div className="param-value">
              {present ? (
                <div className="param-row">
                  <div className="param-control">
                    <ValueField
                      // None is worth offering only when it isn't what × already gives
                      schema={param.default != null ? { ...param.schema, "x-none": true } : param.schema}
                      value={args[name]}
                      onChange={(v) => set(name, v)}
                      path={`${path}.${name}`}
                    />
                  </div>
                  {param.required ? (
                    // Keeps the column, so this field ends where the others do
                    <span className="icon-slot" />
                  ) : (
                    <button className="icon-button" title="Back to the default" onClick={() => unset(name)}>
                      ×
                    </button>
                  )}
                </div>
              ) : (
                <button
                  className="unset-value"
                  title="Set it"
                  onClick={() =>
                    set(
                      name,
                      param.default !== undefined && param.default !== null
                        ? structuredClone(param.default)
                        : defaultFor(param.schema, registry, targets),
                    )
                  }
                >
                  {param.required ? (
                    <span className="bad">required, click to set</span>
                  ) : (
                    <>
                      <span className="mono">{param.default == null ? "not set" : JSON.stringify(param.default)}</span>
                      <span className="muted"> · default</span>
                    </>
                  )}
                </button>
              )}
              <Problems path={`${path}.${name}`} />
            </div>
          </div>
          </Fragment>
        );
      })}
      {unknown.map((name) => (
        <div key={name} className="param">
          <div className="param-name">
            <span className="mono bad" title="Not an argument of this class">
              {name}
            </span>
          </div>
          <div className="param-value">
            <div className="param-row">
              <div className="param-control">
                <AnyInput value={args[name]} onChange={(v) => set(name, v)} />
              </div>
              <button className="icon-button" title="Remove" onClick={() => unset(name)}>
                ×
              </button>
            </div>
            <Problems path={`${path}.${name}`} />
          </div>
        </div>
      ))}
      {hidden > 0 && (
        <button className="more-settings" onClick={() => setMore(!more)} aria-expanded={more}>
          {more ? "Fewer settings" : hidden > 1 ? `${hidden} more settings, at their defaults` : "1 more setting, at its default"}
        </button>
      )}
    </div>
  );
}

function AnyOfField({ schema, value, onChange, path }: FieldProps) {
  const { registry, targets } = useContext(FormContext);
  // Most unions are "X | None", where None is the default that removing the value gives. Only
  // where None means something else (or is what's set now) is it a choice in the list.
  const nullable = schema.anyOf!.some((v) => v.type === "null");
  const offerNone = nullable && (value === null || schema["x-none"] === true);
  const variants = schema.anyOf!.filter((v) => v.type !== "null" || offerNone);
  if (variants.length === 1) {
    return <ValueField schema={variants[0]} value={value} onChange={onChange} path={path} />;
  }
  // A number or None is a number that can be cleared, not a choice of two
  const numbers = variants.filter((v) => v.type === "number" || v.type === "integer");
  if (offerNone && variants.length === 2 && numbers.length === 1) {
    return (
      <NumberInput
        value={value}
        onChange={onChange}
        integer={numbers[0].type === "integer"}
        onClear={() => onChange(null)}
        empty={schema["x-none-label"] ?? "None"}
        hertz={/(^|\.)dt$/.test(path)}
      />
    );
  }
  // An untyped variant fits anything, so typed ones are tried first
  const typed = variants.findIndex((v) => Object.keys(v).length > 0 && matches(v, value));
  const index = typed >= 0 ? typed : Math.max(0, variants.findIndex((v) => matches(v, value)));
  const current = variants[index];
  return (
    <div className="any-of">
      <select
        className="input variant"
        value={index}
        onChange={(e) => onChange(defaultFor(variants[Number(e.target.value)], registry, targets))}
      >
        {variants.map((variant, i) => (
          <option key={i} value={i}>
            {variantLabel(variant)}
          </option>
        ))}
      </select>
      {current.type !== "null" && (
        <div className="any-of-value">
          <ValueField schema={current} value={value} onChange={onChange} path={path} />
        </div>
      )}
    </div>
  );
}

function RefField({ allowed, value, onChange }: { allowed: string[]; value: unknown; onChange: (v: unknown) => void }) {
  const { targets } = useContext(FormContext);
  const current = isPlainObject(value) ? String(value.$ref ?? "") : "";
  const fitting = targets.filter((t) => fitsRef(t, allowed));
  const missing = current && !targets.some((t) => t.id === current);
  return (
    <select className="input ref" value={current} onChange={(e) => onChange({ $ref: e.target.value })}>
      {!current && <option value="">Pick one…</option>}
      {missing && <option value={current}>{current} (missing)</option>}
      {fitting.map((t) => (
        <option key={t.id} value={t.id}>
          → {t.id}
          {t.about && ` · ${t.about}`}
        </option>
      ))}
    </select>
  );
}

/** An MDP function, picked from those of its category, and its arguments. */
function FnField({
  category,
  value,
  onChange,
  path,
  flat = false,
}: Omit<FieldProps, "schema"> & {
  category: string;
  /** A row of its own, with its arguments as rows after it, not nested inside it */
  flat?: boolean;
}) {
  const { registry, code } = useContext(FormContext);
  const fn = isPlainObject(value) ? value : {};
  if (tagOf(fn) === "$code") {
    return (
      <div className="code-value" title="Python that the builder can't edit">
        <span className="kind">code</span> <span className="mono">{String(fn.$code)}</span>
      </div>
    );
  }
  const name = String(fn.$fn ?? "");
  const args = isPlainObject(fn.args) ? fn.args : {};
  const info = registry?.functions[name];

  const pick = (next: string) => {
    // Arguments the new function also takes are kept
    const params = registry?.functions[next]?.params ?? {};
    const kept = Object.fromEntries(Object.entries(args).filter(([k]) => k in params));
    onChange(Object.keys(kept).length ? { $fn: next, args: kept } : { $fn: next });
  };

  // Writing your own is offered for the kinds of function there's a template for
  const kind = FUNCTION_KINDS[category] ? category : null;
  const module = name.includes(".") ? name.slice(0, name.lastIndexOf(".")) : "";
  const yours = Boolean(code?.modules.includes(module));
  const writeNew = () =>
    kind && code?.open({ module: FUNCTION_KINDS[kind].module, category: kind, create: true, onUse: pick });

  const picker = (
    <>
      <div className="fn-pick">
        <select
          className="input"
          value={name}
          onChange={(e) => (e.target.value === WRITE_YOUR_OWN ? writeNew() : pick(e.target.value))}
        >
          {!info && <option value={name}>{name || "Pick a function…"}</option>}
          <FnOptions category={category} />
        </select>
        {yours && kind && (
          <button
            className="button secondary"
            title={`Edit ${module}.py`}
            onClick={() => code?.open({ module, category: kind, fn: name, args, onUse: pick })}
          >
            Edit code
          </button>
        )}
      </div>
      {info?.doc && <p className="doc">{info.doc}</p>}
    </>
  );
  const argsForm = info && Object.keys(info.params).length > 0 && (
    <ParamsForm
      params={info.params}
      args={args}
      path={`${path}.args`}
      onChange={(next) => onChange(Object.keys(next).length ? { ...fn, args: next } : { $fn: name })}
    />
  );
  if (flat) {
    return (
      <>
        <Row label="function">{picker}</Row>
        {/* Its arguments belong to it, so they hang off it */}
        {argsForm && <div className="fn-args">{argsForm}</div>}
      </>
    );
  }
  return (
    <div className="fn-field">
      {picker}
      {argsForm}
    </div>
  );
}

/**
 * The functions of a category, by module, and writing your own when there's a template for
 * that kind of function.
 */
function FnOptions({ category }: { category: string }) {
  const { registry, code } = useContext(FormContext);
  const choices = Object.entries(registry?.functions ?? {}).filter(([, f]) => fitsCategory(f.category, category));
  const groups = groupBy(choices, ([n]) => (n.includes(".") ? n.slice(0, n.lastIndexOf(".")) : ""));
  return (
    <>
      {groups.map(([module, fns]) => (
        <optgroup key={module} label={module || "functions"}>
          {fns.map(([n]) => (
            <option key={n} value={n}>
              {n.slice(module.length ? module.length + 1 : 0)}
            </option>
          ))}
        </optgroup>
      ))}
      {FUNCTION_KINDS[category] && code && (
        <option value={WRITE_YOUR_OWN}>✎ Write your own {FUNCTION_KINDS[category].noun}…</option>
      )}
    </>
  );
}

/** A value class like NoisyValue, and its arguments. */
function ObjField({ name, value, onChange, path }: Omit<FieldProps, "schema"> & { name?: string }) {
  const { registry } = useContext(FormContext);
  const obj = isPlainObject(value) ? value : {};
  const cls = String(obj.$obj ?? name ?? "");
  const info = registry?.values[cls];
  if (!info) return <AnyInput value={value} onChange={onChange} />;
  return (
    <div className="fn-field">
      {info.doc && <p className="doc">{info.doc}</p>}
      <ParamsForm
        params={info.params}
        args={isPlainObject(obj.args) ? obj.args : {}}
        path={`${path}.args`}
        onChange={(args) => onChange({ $obj: cls, args })}
      />
    </div>
  );
}

/** A tensor's values, and whether it's repeated for every environment. */
function TensorField({ value, onChange }: { value: unknown; onChange: (v: unknown) => void }) {
  const tensor = isPlainObject(value) ? value : { $tensor: [0] };
  return (
    <div className="tensor-field">
      <AnyInput value={tensor.$tensor} onChange={(v) => onChange({ ...tensor, $tensor: v })} />
      <label className="toggle" title="One copy for every environment, shaped (num_envs, …)">
        <input
          type="checkbox"
          checked={Boolean(tensor.per_env)}
          onChange={(e) => onChange({ ...tensor, per_env: e.target.checked })}
        />
        per env
      </label>
    </div>
  );
}

function TupleField({ items, value, onChange, path }: Omit<FieldProps, "schema"> & { items: Schema[] }) {
  const values = Array.isArray(value) ? value : [];
  const set = (i: number, v: unknown) => onChange(items.map((_, j) => (j === i ? v : values[j] ?? 0)));
  return (
    <div className="tuple">
      {items.map((item, i) =>
        // An untyped item is a number more often than not, like a (min, max) range
        Object.keys(item).length === 0 || item.type === "number" || item.type === "integer" ? (
          <NumberInput key={i} value={values[i]} onChange={(v) => set(i, v)} integer={item.type === "integer"} />
        ) : (
          <ValueField key={i} schema={item} value={values[i]} onChange={(v) => set(i, v)} path={`${path}[${i}]`} />
        ),
      )}
    </div>
  );
}

function ListField({ item, value, onChange, path }: Omit<FieldProps, "schema"> & { item: Schema }) {
  const { registry, targets } = useContext(FormContext);
  const values = Array.isArray(value) ? value : [];
  return (
    <div className="list">
      {values.map((v, i) => (
        <div key={i} className="param-row">
          <div className="param-control">
            <ValueField
              schema={item}
              value={v}
              onChange={(next) => onChange(values.map((old, j) => (j === i ? next : old)))}
              path={`${path}[${i}]`}
            />
          </div>
          <button className="icon-button" title="Remove" onClick={() => onChange(values.filter((_, j) => j !== i))}>
            ×
          </button>
        </div>
      ))}
      <button className="add-button" onClick={() => onChange([...values, defaultFor(item, registry, targets)])}>
        + Add
      </button>
    </div>
  );
}

/** A TypedDict: its keys, the optional ones only once they're set. */
function ObjectField({ schema, value, onChange, path }: FieldProps) {
  const object = isPlainObject(value) ? value : {};
  const required = schema.required ?? [];
  const params: Record<string, ParamInfo> = {};
  for (const [name, property] of Object.entries(schema.properties ?? {})) {
    // The old way of passing a function its params; a function is now constructed with them
    if (name === "params" && schema.properties?.fn) continue;
    params[name] = { required: required.includes(name), schema: property };
  }
  // Required keys first
  const ordered = Object.fromEntries(
    Object.entries(params).sort(([, a], [, b]) => Number(b.required) - Number(a.required)),
  );
  return <ParamsForm params={ordered} args={object} onChange={onChange} path={path} />;
}

/** A dict of named items, like a reward manager's rewards. */
function MapField({ item, value, onChange, path }: Omit<FieldProps, "schema"> & { item: Schema }) {
  const { registry, targets, code } = useContext(FormContext);
  const entries = Object.entries(isPlainObject(value) ? value : {});
  const [newKey, setNewKey] = useState("");
  // The one function-holding item opened to show its settings
  const [open, setOpen] = useState<string | null>(null);
  // Items with settings of their own get a card each; plain values a row
  const cards = item.type === "object" && Boolean(item.properties);

  const rename = (from: string, to: string) => {
    if (!to || to === from || entries.some(([k]) => k === to)) return;
    onChange(Object.fromEntries(entries.map(([k, v]) => [k === from ? to : k, v])));
  };
  const setItem = (key: string, v: unknown) => onChange(Object.fromEntries(entries.map(([k, old]) => [k, k === key ? v : old])));
  const remove = (key: string) => onChange(Object.fromEntries(entries.filter(([k]) => k !== key)));
  const add = () => {
    const key = newKey.trim();
    if (!key || entries.some(([k]) => k === key)) return;
    onChange({ ...Object.fromEntries(entries), [key]: defaultFor(item, registry, targets) });
    setNewKey("");
  };

  // Items that each hold a function, like rewards, are added by picking the function, which
  // is the choice that matters; they're named after it, and can be renamed
  const fnCategory = cards ? item.properties?.fn?.["x-fn"] : undefined;
  const addFunction = (fn: string, extra: Record<string, unknown> = {}) => {
    const base = fn.slice(fn.lastIndexOf(".") + 1);
    let key = base;
    for (let n = 2; entries.some(([k]) => k === key); n++) key = `${base}_${n}`;
    const blank = defaultFor(item, registry, targets);
    const added: Record<string, unknown> = { ...(isPlainObject(blank) ? blank : {}), fn: { $fn: fn }, ...extra };
    // A weight of 0 would make the new reward do nothing
    if (added.weight === 0) added.weight = 1;
    onChange({ ...Object.fromEntries(entries), [key]: added });
    // Opened, since its settings are what's set next
    setOpen(key);
  };
  const pickToAdd = (choice: string, extra: Record<string, unknown>) => {
    if (choice !== WRITE_YOUR_OWN) return addFunction(choice, extra);
    if (fnCategory && FUNCTION_KINDS[fnCategory]) {
      const kind = FUNCTION_KINDS[fnCategory];
      code?.open({ module: kind.module, category: fnCategory, create: true, onUse: (fn) => addFunction(fn, extra) });
    }
  };

  if (fnCategory) {
    const noun = FUNCTION_KINDS[fnCategory]?.noun;
    // Terminations that end an episode as a failure, and timeouts that end it without one, are
    // told apart by a flag, which reads better as the section each is in
    const isTimeout = (v: unknown) => isPlainObject(v) && v.time_out === true;
    const groups = item.properties?.time_out
      ? [
          {
            title: "Terminations",
            doc: "End the episode as a failure, like falling over, which training learns to avoid.",
            add: "a termination",
            entries: entries.filter(([, v]) => !isTimeout(v)),
            extra: {},
          },
          {
            title: "Timeouts",
            doc: "End the episode without it being a failure, like running out of time, so training doesn't learn to avoid it.",
            add: "a timeout",
            entries: entries.filter(([, v]) => isTimeout(v)),
            extra: { time_out: true },
          },
        ]
      : [
          {
            title: noun ? `${noun.charAt(0).toUpperCase()}${noun.slice(1)}s` : null,
            doc: null,
            add: noun ? `${/^[aeiou]/.test(noun) ? "an" : "a"} ${noun}` : "one",
            entries,
            extra: {},
          },
        ];
    return (
      <div className={`term-groups${groups[0].title ? " sectioned" : ""}`}>
        {groups.map((group) => (
          <section key={group.title ?? "all"} className="term-group">
            {group.title && (
              <header className="term-group-head">
                <h4>
                  {group.title}
                  <span className="term-count">{group.entries.length}</span>
                </h4>
                {group.doc && <p className="muted small">{group.doc}</p>}
              </header>
            )}
            <div className="terms">
              {group.entries.map(([key, v]) => (
                <Term
                  key={key}
                  name={key}
                  item={item}
                  value={v}
                  path={`${path}.${key}`}
                  open={open === key}
                  onToggle={() => setOpen(open === key ? null : key)}
                  onChange={(next) => setItem(key, next)}
                  onRename={(to) => {
                    rename(key, to);
                    setOpen(to);
                  }}
                  onRemove={() => remove(key)}
                />
              ))}
            </div>
            <select
              className="map-add-fn"
              value=""
              onChange={(e) => e.target.value && pickToAdd(e.target.value, group.extra)}
            >
              <option value="">+ Add {group.add}…</option>
              <FnOptions category={fnCategory} />
            </select>
          </section>
        ))}
      </div>
    );
  }

  return (
    <div className={cards ? "map cards" : "map"}>
      {entries.map(([key, v]) =>
        cards ? (
          <div key={key} className="map-card">
            <div className="map-card-head">
              <KeyInput value={key} onRename={(to) => rename(key, to)} />
              <button className="icon-button" title={`Remove ${key}`} onClick={() => remove(key)}>
                ×
              </button>
            </div>
            <ValueField schema={item} value={v} onChange={(next) => setItem(key, next)} path={`${path}.${key}`} />
          </div>
        ) : (
          <div key={key} className="map-row">
            <KeyInput value={key} onRename={(to) => rename(key, to)} />
            <div className="param-control">
              <ValueField schema={item} value={v} onChange={(next) => setItem(key, next)} path={`${path}.${key}`} />
            </div>
            <button className="icon-button" title={`Remove ${key}`} onClick={() => remove(key)}>
              ×
            </button>
          </div>
        ),
      )}
      <div className="map-add">
        <input
          className="input mono"
          placeholder={cards ? "new name" : "new key"}
          value={newKey}
          onChange={(e) => setNewKey(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && add()}
        />
        <button className="add-button" onClick={add} disabled={!newKey.trim()}>
          + Add
        </button>
      </div>
    </div>
  );
}

/**
 * An item that holds a function, like a reward: one line with its name and weight, the two
 * things most looked at, which opens to show the function and its settings.
 */
function Term({
  name,
  item,
  value,
  path,
  open,
  onToggle,
  onChange,
  onRename,
  onRemove,
}: {
  name: string;
  item: Schema;
  value: unknown;
  path: string;
  open: boolean;
  onToggle: () => void;
  onChange: (value: unknown) => void;
  onRename: (to: string) => void;
  onRemove: () => void;
}) {
  const { problems } = useContext(FormContext);
  const term = isPlainObject(value) ? value : {};
  const fn = isPlainObject(term.fn) ? String(term.fn.$fn ?? term.fn.$code ?? "") : "";
  const fnName = fn.slice(fn.lastIndexOf(".") + 1);
  // The function's plain settings, shown on the line where there's room for them
  const fnArgs = isPlainObject(term.fn) && isPlainObject(term.fn.args) ? term.fn.args : {};
  const summary = Object.entries(fnArgs)
    .filter(([, v]) => ["number", "string", "boolean"].includes(typeof v))
    .map(([k, v]) => `${k} ${typeof v === "number" ? Number(v.toPrecision(4)) : String(v)}`)
    .join(" · ");
  const bad = problems.some((p) => p.where.startsWith(path));
  // The weight is on the line, and whether it's a timeout is the section it's in, so the form
  // below leaves them out
  const weighted = Boolean(item.properties?.weight);
  const timeouts = Boolean(item.properties?.time_out);
  const fnSchema = item.properties?.fn;
  // The function is a row of the form, and "params" is the old way of passing it arguments
  const apart = ["weight", "time_out", ...(fnSchema ? ["fn", "params"] : [])].filter((k) => item.properties?.[k]);
  const weight = term.weight;
  const kept = Object.fromEntries(Object.entries(term).filter(([k]) => apart.includes(k)));
  const rest = Object.fromEntries(Object.entries(term).filter(([k]) => !apart.includes(k)));
  const unused = UNUSED_ITEM_SETTINGS[item.title ?? ""] ?? [];
  const properties = Object.fromEntries(
    Object.entries(item.properties ?? {}).filter(([k]) => !apart.includes(k) && !(unused.includes(k) && !(k in term))),
  );
  const settings: Schema = { ...item, properties, required: (item.required ?? []).filter((r) => !apart.includes(r)) };
  // Like "Observation settings", for ObservationConfig
  const settingsTitle = `${humanize((item.title ?? "item").replace(/Config$/, "").replace(/([a-z])([A-Z])/g, "$1_$2").toLowerCase())} settings`;

  return (
    <div className={`term${open ? " open" : ""}`}>
      <div className={`term-row${weighted ? "" : " unweighted"}`}>
        <button className="term-toggle" onClick={onToggle} aria-expanded={open}>
          <span className="term-caret" aria-hidden>
            ▸
          </span>
          <span className="term-name">{name}</span>
          {fnName && fnName !== name && <span className="term-fn">{fnName}</span>}
          {summary && <span className="term-args">{summary}</span>}
          {bad && <span className="dot status-failed" title="Has problems" />}
        </button>
        {weighted && (
          <div className="term-weight" title="Weight">
            <NumberInput value={weight} onChange={(w) => onChange({ ...term, weight: w })} />
          </div>
        )}
        <button className="icon-button" title={`Remove ${name}`} onClick={onRemove}>
          ×
        </button>
      </div>
      {open && (
        <div className="term-body">
          <Row label="name">
            <KeyInput value={name} onRename={onRename} />
          </Row>
          {timeouts && (
            <Row label="section" hint="Whether it ends the episode as a failure, or as a timeout">
              <select
                className="input"
                value={term.time_out === true ? "timeout" : "termination"}
                onChange={(e) => {
                  const { time_out: _, ...others } = term;
                  onChange(e.target.value === "timeout" ? { ...others, time_out: true } : others);
                }}
              >
                <option value="termination">Terminations</option>
                <option value="timeout">Timeouts</option>
              </select>
            </Row>
          )}
          {fnSchema && (
            <FnField
              category={fnSchema["x-fn"] ?? "any"}
              value={term.fn}
              onChange={(next) => onChange({ ...term, fn: next })}
              path={`${path}.fn`}
              flat
            />
          )}
          {Object.keys(properties).length > 0 && (
            <>
              {fnSchema && <h4 className="term-subhead">{settingsTitle}</h4>}
              <ParamsForm
                params={Object.fromEntries(
                  Object.entries(properties).map(([k, s]) => [k, { required: (settings.required ?? []).includes(k), schema: s }]),
                )}
                args={rest}
                path={path}
                onChange={(next) => onChange({ ...next, ...kept })}
              />
            </>
          )}
          {apart.map((k) => (
            <Problems key={k} path={`${path}.${k}`} />
          ))}
        </div>
      )}
    </div>
  );
}

/**
 * Which way a number that can have noise is asked for: alone, as kp might be, or per joint as
 * well, for a dict from joint names or patterns to values. Null for any other schema.
 */
function perNameShape(schema: Schema): { cell: Cell; perName: boolean } | null {
  const variants = (schema.anyOf ?? []).filter((v) => v.type !== "null");
  const has = (test: (v: Schema) => boolean) => variants.some(test);
  const isRange = (v: Schema | undefined) =>
    v?.type === "array" && v.prefixItems?.length === 2 && v.prefixItems.every((i) => i.type === "number");
  const perName = variants.find((v) => v.type === "object" && !v.properties);
  const rest = variants.filter((v) => v !== perName);
  if (has((v) => v.type === "number") && has((v) => v["x-obj"] === "NoisyValue")) {
    if (rest.some((v) => v.type !== "number" && v["x-obj"] !== "NoisyValue")) return null;
    return { cell: "noisy", perName: Boolean(perName) };
  }
  // A dict alongside it, of the same kind of value, is one per joint
  if (!perName || rest.length !== 1) return null;
  const item = typeof perName.additionalProperties === "object" ? perName.additionalProperties : undefined;
  if (rest[0].type === "number" && item?.type === "number") return { cell: "number", perName: true };
  if (isRange(rest[0]) && isRange(item)) return { cell: "range", perName: true };
  return null;
}

/** What each line of per-joint values holds. */
type Cell = "noisy" | "number" | "range";

/** Low and high, as clip and limit take them. */
function RangeInput({ value, onChange }: { value: unknown; onChange: (v: unknown) => void }) {
  const [low, high] = Array.isArray(value) ? value : [null, null];
  return (
    <div className="range-input">
      <NumberInput value={low} onChange={(v) => onChange([v, high ?? v])} />
      <span className="muted">to</span>
      <NumberInput value={high} onChange={(v) => onChange([low ?? v, v])} />
    </div>
  );
}

const noisyValue = (value: number, noise: number) => ({ $obj: "NoisyValue", args: { value, noise } });

/** A number, with random noise added to it on each reset if you add some. */
function NoisyNumber({ value, onChange }: { value: unknown; onChange: (v: unknown) => void }) {
  const noisy = tagOf(value) === "$obj" && isPlainObject(value);
  const args = noisy && isPlainObject(value.args) ? value.args : {};
  const base = noisy ? args.value : value;
  const baseNumber = typeof base === "number" ? base : 0;
  return (
    <div className="noisy-number">
      <NumberInput
        value={base}
        onChange={(v) => onChange(noisy ? noisyValue(v, Number(args.noise ?? 0)) : v)}
      />
      {noisy ? (
        <span className="noise" title="Random noise added on each reset, up to this much either way">
          <span className="muted">±</span>
          <NumberInput value={args.noise ?? 0} onChange={(n) => onChange(noisyValue(baseNumber, n))} />
          <button className="icon-button" title="No noise" aria-label="Remove the noise" onClick={() => onChange(baseNumber)}>
            ×
          </button>
        </span>
      ) : (
        <button
          className="add-noise"
          title="Add random noise to it on each reset"
          onClick={() => onChange(noisyValue(baseNumber, 0.1))}
        >
          ± noise
        </button>
      )}
    </div>
  );
}

/**
 * A value for every joint, or one per joint name or pattern: a number, which can have noise, or
 * a range. One value alone applies to every joint; adding a line makes them per name.
 */
function PerNameValues({ cell, value, onChange }: { cell: Cell; value: unknown; onChange: (v: unknown) => void }) {
  const { names, pointAt } = useContext(FormContext);
  const joints = names?.joint ?? [];
  const perName = isPlainObject(value) && tagOf(value) === null;
  const rows: [string | null, unknown][] = perName ? Object.entries(value) : [[null, value ?? (cell === "range" ? [-1, 1] : 0)]];
  const write = (next: [string | null, unknown][]) => {
    if (next.length === 1 && next[0][0] === null) return onChange(next[0][1]);
    onChange(Object.fromEntries(next.map(([k, v]) => [k ?? ".*", v])));
  };
  const add = (pattern: string) => {
    if (rows.some(([k]) => k === pattern)) return;
    const last = rows[rows.length - 1]?.[1];
    // A new line starts with the last one's value, which is most often close
    write([...rows, [pattern, last === undefined || last === null ? (cell === "range" ? [-1, 1] : 0) : structuredClone(last)]]);
  };

  return (
    <div className="per-name">
      {rows.map(([key, v], i) => (
        <div key={key ?? "*"} className="per-name-row" {...pointing(pointAt, { kind: "joint", patterns: [key ?? ".*"] })}>
          {key === null ? (
            <span className="per-name-all">every joint</span>
          ) : (
            <span className="per-name-key" title={matchTitle(key, joints)}>
              <KeyInput
                value={key}
                onRename={(to) => {
                  if (to !== key && !rows.some(([k]) => k === to)) write(rows.map(([k, old]) => [k === key ? to : k, old]));
                }}
              />
              {joints.length > 0 && <span className="match-count">{joints.filter((j) => fullMatch(key, j)).length}</span>}
            </span>
          )}
          {(() => {
            const set = (next: unknown) => write(rows.map(([k, old], j) => [k, j === i ? next : old]));
            if (cell === "range") return <RangeInput value={v} onChange={set} />;
            if (cell === "number") return <NumberInput value={v} onChange={set} />;
            return <NoisyNumber value={v} onChange={set} />;
          })()}
          {rows.length > 1 && (
            <button className="icon-button" title="Remove this line" onClick={() => write(rows.filter((_, j) => j !== i))}>
              ×
            </button>
          )}
        </div>
      ))}
      <NamePicker kind="joint" names={joints} taken={rows.map(([k]) => k ?? ".*")} onPick={add} title="Set it for a joint or group" />
    </div>
  );
}

const matchTitle = (pattern: string, names: string[]) => {
  const matched = names.filter((n) => fullMatch(pattern, n));
  return matched.length ? `Matches ${matched.join(", ")}` : names.length ? "Matches nothing" : "";
};

/** A list of joint or link names, or patterns for them, picked from the robot's. */
function NamesField({
  kind,
  value,
  onChange,
  nullable,
}: {
  kind: "joint" | "link";
  value: unknown;
  onChange: (v: unknown) => void;
  nullable: boolean;
}) {
  const { names, pointAt } = useContext(FormContext);
  const all = names?.[kind] ?? [];
  const patterns = typeof value === "string" ? [value] : Array.isArray(value) ? value.filter((v): v is string => typeof v === "string") : [];
  const set = (next: string[]) => onChange(next.length || !nullable ? next : null);
  const covered = all.filter((n) => patterns.some((p) => fullMatch(p, n)));

  return (
    <div className="names-field" {...pointing(pointAt, { kind, patterns })}>
      <div className="chips">
          {patterns.map((p) => (
            <span
              key={p}
              className="chip"
              title={matchTitle(p, all)}
              onMouseEnter={() => pointAt?.("hover", { kind, patterns: [p] })}
              // Back to the whole field's, which the pointer is still over
              onMouseLeave={() => pointAt?.("hover", { kind, patterns })}
            >
              <span className="mono">{p === ".*" ? `every ${kind}` : p}</span>
              {all.length > 0 && <span className="match-count">{all.filter((n) => fullMatch(p, n)).length}</span>}
              <button aria-label={`Remove ${p}`} onClick={() => set(patterns.filter((q) => q !== p))}>
                ×
              </button>
            </span>
          ))}
        <NamePicker kind={kind} names={all} taken={patterns} covered={covered} onPick={(p) => set([...patterns, p])} title={`Add ${kind}s`} />
      </div>
      {all.length > 0 && (
        <p className="muted small">
          {covered.length === all.length ? `All ${all.length} ${kind}s` : `${covered.length} of ${all.length} ${kind}s`}
          {covered.length > 0 && covered.length < all.length && `: ${covered.join(", ")}`}
        </p>
      )}
    </div>
  );
}

/**
 * Picking a joint or link: a + that opens a typeahead over every one, the groups they fall
 * into like every hip, and each by name. What's typed can be added as a pattern of its own.
 */
function NamePicker({
  kind,
  names,
  taken,
  covered = [],
  onPick,
  title,
}: {
  kind: "joint" | "link";
  names: string[];
  taken: string[];
  covered?: string[];
  onPick: (pattern: string) => void;
  title: string;
}) {
  const { pointAt } = useContext(FormContext);
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const [active, setActive] = useState(0);

  const options: { pattern: string; label: string; note?: string }[] = [
    ...(taken.includes(".*") ? [] : [{ pattern: ".*", label: `Every ${kind}`, note: names.length ? `${names.length}` : undefined }]),
    ...groupPatterns(names)
      .filter((g) => !taken.includes(g.pattern))
      .map((g) => ({ pattern: g.pattern, label: g.pattern, note: `${g.count}` })),
    ...names
      .filter((n) => !covered.includes(n) && !taken.includes(exactPattern(n)))
      .map((n) => ({ pattern: exactPattern(n), label: n })),
  ];
  const query = draft.trim();
  const shown = query
    ? options.filter((o) => `${o.label} ${o.pattern}`.toLowerCase().includes(query.toLowerCase()))
    : options;
  // What's typed is a pattern too, offered last so a suggestion is what Enter takes
  const choices =
    query && !taken.includes(query) && !shown.some((o) => o.pattern === query)
      ? [...shown, { pattern: query, label: query, note: names.length ? `${names.filter((n) => fullMatch(query, n)).length}` : undefined, typed: true }]
      : shown;
  const current = choices[Math.min(active, choices.length - 1)];

  // The robot shows the joints of the choice Enter would take
  useEffect(() => {
    if (open) pointAt?.("focus", current ? { kind, patterns: [current.pattern] } : null);
  }, [open, current?.pattern]); // eslint-disable-line react-hooks/exhaustive-deps

  const close = () => {
    setOpen(false);
    setDraft("");
    setActive(0);
    pointAt?.("focus", null);
    pointAt?.("hover", null);
  };
  const pick = (pattern: string) => {
    onPick(pattern);
    close();
  };

  if (!open) {
    return (
      <button className="icon-button add-name" title={title} aria-label={title} onClick={() => setOpen(true)}>
        +
      </button>
    );
  }
  return (
    // Its focus is its own: the field around it would point at all of its names instead
    <div className="name-picker" onFocus={(e) => e.stopPropagation()} onBlur={(e) => e.stopPropagation()}>
      <input
        className="input mono"
        autoFocus
        placeholder={`A ${kind}, a group or a pattern`}
        title="Pick one, or type a regular expression, matched against the whole name"
        value={draft}
        onChange={(e) => {
          setDraft(e.target.value);
          setActive(0);
        }}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") setActive((i) => Math.min(i + 1, choices.length - 1));
          else if (e.key === "ArrowUp") setActive((i) => Math.max(i - 1, 0));
          else if (e.key === "Enter" && current) pick(current.pattern);
          else if (e.key === "Escape") close();
          else return;
          e.preventDefault();
        }}
        // Leaving it adds nothing: what's typed may have been only a look at what it matches
        onBlur={close}
      />
      {choices.length > 0 && (
        <ul className="typeahead" role="listbox">
          {choices.map((o) => (
            <li
              key={o.pattern}
              role="option"
              aria-selected={o === current}
              className={o === current ? "active" : undefined}
              // Picked before the input's blur closes the list
              onMouseDown={(e) => {
                e.preventDefault();
                pick(o.pattern);
              }}
              onMouseEnter={() => pointAt?.("hover", { kind, patterns: [o.pattern] })}
              onMouseLeave={() => pointAt?.("hover", null)}
            >
              <span className="mono">{"typed" in o ? `Add pattern ${o.label}` : o.label}</span>
              {o.note !== undefined && <span className="match-count">{o.note}</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** A key that's renamed when the field is left, so typing doesn't move it around. */
function KeyInput({ value, onRename }: { value: string; onRename: (to: string) => void }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  return (
    <input
      className="input mono key"
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => (draft.trim() ? onRename(draft.trim()) : setDraft(value))}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
    />
  );
}

/** A number, kept as text while it's typed so "-" and "0." aren't thrown away. */
export function NumberInput({
  value,
  onChange,
  integer = false,
  step,
  onClear,
  empty,
  hertz = false,
}: {
  value: unknown;
  onChange: (v: number) => void;
  integer?: boolean;
  step?: number;
  /** Where the field may be cleared, what clearing it does, and what an empty one means */
  onClear?: () => void;
  empty?: string;
  /** Show the seconds as a rate after the field */
  hertz?: boolean;
}) {
  const shown = typeof value === "number" ? String(value) : "";
  const [draft, setDraft] = useState(shown);
  useEffect(() => {
    if (draft.trim() === "" ? value !== null : Number(draft) !== value) setDraft(shown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);
  const input = (
    <input
      className="input number"
      type="number"
      step={step ?? (integer ? 1 : "any")}
      value={draft}
      placeholder={empty}
      onChange={(e) => {
        setDraft(e.target.value);
        const n = Number(e.target.value);
        if (e.target.value.trim() === "") {
          onClear?.();
        } else if (Number.isFinite(n)) onChange(integer ? Math.trunc(n) : n);
      }}
      onBlur={() => setDraft(shown)}
    />
  );
  if (!hertz) return input;
  const rate = typeof value === "number" && value > 0 ? 1 / value : null;
  return (
    <div className="number-with-unit">
      {input}
      {rate !== null && <span className="unit-hint">{Number(rate.toPrecision(4))} Hz</span>}
    </div>
  );
}

/**
 * Any JSON value. What's typed is read as JSON when it is JSON, so 0.8 is a number and
 * [1, 2] a list, and as text otherwise.
 */
export function AnyInput({ value, onChange }: { value: unknown; onChange: (v: unknown) => void }) {
  const shown = typeof value === "string" ? value : value === undefined ? "" : JSON.stringify(value);
  const [draft, setDraft] = useState(shown);
  useEffect(() => setDraft(shown), [shown]);
  const commit = () => {
    if (draft === shown) return;
    try {
      onChange(JSON.parse(draft));
    } catch {
      onChange(draft);
    }
  };
  return (
    <input
      className="input mono"
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && commit()}
    />
  );
}

/** A labelled row, for the forms the builder lays out itself. */
export function Row({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <div className="param">
      <div className="param-name" title={hint ?? label}>
        <span>{humanize(label)}</span>
      </div>
      <div className="param-value">{children}</div>
    </div>
  );
}
