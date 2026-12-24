// Forms for a spec's values, drawn from the JSON Schema the registry reads off the code
import { useContext, useState } from "react";
import type { ParamInfo, Schema } from "./api";
import { FnPicker } from "./FnPicker";
import { itemFunction, itemNoun, newItem } from "./items";
import { FormContext, WRITE_YOUR_OWN } from "./formContext";
import { AnyInput, DocText, NoisyNumber, NumberInput, RenameInput, Row } from "./inputs";
import { KeptLinksField, NamesField, perNameShape, PerNameValues } from "./NameFields";
import { defaultFor, fitsRef, humanize, isPlainObject, matches, problemsAt, tagOf, variantLabel } from "./spec";
import { FUNCTION_KINDS } from "./templates";

// Show up to this many unset settings, dimmed. Hide them if there are more.
const UNSET_SHOWN = 8;

// Settings nearly never changed, which only crowd the form: left out of it, though a spec that
// sets them keeps what it sets
const NOT_SHOWN = new Set(["logging_enabled", "logging_tag"]);
// Arguments that are the alternative to a manager, which gives the same thing
const REPLACED_BY: Record<string, string[]> = {
  entity: ["actuator_manager"],
  dofs_idx: ["actuator_manager"],
};
// An observation's description and units aren't read by anything yet
const UNUSED_ITEM_SETTINGS: Record<string, string[]> = { ObservationConfig: ["description", "units"] };

/** Whether the value at a path is a list of the robot's joints or links, which only its name says. */
function namesKindAt(path: string): "joint" | "link" | null {
  if (/(^|\.)(joint_names|actuator_joints)$/.test(path)) return "joint";
  if (/(^|\.)links?_names$/.test(path)) return "link";
  return null;
}

/** Whether the value at a path is a time step, which reads more easily as a rate too. */
const isTimeStep = (path: string) => /(^|\.)dt$/.test(path);

interface FieldProps {
  schema: Schema;
  value: unknown;
  onChange: (value: unknown) => void;
  /** Where the server reports this value's problems, like "managers[2] (actions).scale" */
  path: string;
}

/** The field for a value, by its schema; tagged values get theirs whatever the schema says. */
export function ValueField({ schema, value, onChange, path }: FieldProps) {
  // Check the path and the value's tag before the schema, because they say more. Only the path
  // says a list of strings is joint names. A tagged value is edited as its tag says.
  const tag = tagOf(value);
  const names = namesKindAt(path);
  if (/(^|\.)links_to_keep$/.test(path)) return <KeptLinksField value={value} onChange={onChange} />;
  if (names && (schema.anyOf ?? [schema]).some((v) => v.type === "array" && v.items?.type === "string")) {
    const nullable = Boolean(schema.anyOf?.some((v) => v.type === "null"));
    return <NamesField kind={names} value={value} onChange={onChange} nullable={nullable} />;
  }
  // A number, maybe with noise, or a range, for every joint or one per joint
  const shape = perNameShape(schema);
  if (shape?.perName && (shape.cell === "range" || !Array.isArray(value)))
    return <PerNameValues cell={shape.cell} value={value} onChange={onChange} />;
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
      <select className="input" value={JSON.stringify(value)} onChange={(e) => onChange(JSON.parse(e.target.value))}>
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
      return (
        <NumberInput value={value} onChange={onChange} integer={schema.type === "integer"} hertz={isTimeStep(path)} />
      );
    case "string":
      return <input className="input" value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} />;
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
}: {
  params: Record<string, ParamInfo>;
  args: Record<string, unknown>;
  onChange: (args: Record<string, unknown>) => void;
  path: string;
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
  // An entity or DOF index is another way to give what a manager gives. If the class takes a
  // manager, hide the other argument unless the spec already sets it.
  const replaced = (name: string) => REPLACED_BY[name]?.some((by) => by in params) && !(name in args);
  // A tensor is for code to pass, like a command manager's command, and has no good way to
  // be typed in, so an optional one is only shown once it's set
  const tensorOnly = (name: string, param: ParamInfo) =>
    !param.required &&
    !(name in args) &&
    (param.schema.anyOf ?? [param.schema]).every((s) => s["x-tensor"] || s.type === "null");
  const entries = Object.entries(params).filter(
    ([name, param]) =>
      !NOT_SHOWN.has(name) && !replaced(name) && !tensorOnly(name, param) && !(param.deprecated && !(name in args)),
  );
  const shown = (name: string, param: ParamInfo) =>
    name in args || param.required || problems.some((p) => p.where.startsWith(`${path}.${name}`));
  const unsetCount = entries.filter(([name, param]) => !shown(name, param)).length;
  const hidden = unsetCount > UNSET_SHOWN ? unsetCount : 0;
  const visible = more || !hidden ? entries : entries.filter(([name, param]) => shown(name, param));

  return (
    <div className="params">
      <Problems path={path} />
      {visible.map(([name, param]) => {
        const present = name in args;
        return (
          <div key={name} className={`param${present ? "" : " unset"}`}>
            <div
              className={`param-name${param.doc ? " documented" : ""}`}
              title={param.doc ? `${name}: ${param.doc.replace(/`/g, "")}` : name}
            >
              <span>{humanize(name)}</span>
              {param.required && (
                <span className="required" title="Required">
                  *
                </span>
              )}
              {param.deprecated && (
                <span className="deprecated" title={param.doc ?? "On its way out"}>
                  deprecated
                </span>
              )}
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
          {more
            ? "Fewer settings"
            : hidden > 1
              ? `${hidden} more settings, at their defaults`
              : "1 more setting, at its default"}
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
  // In a spec a tensor is a constant, so where a number is taken too it says nothing more; a
  // value that changes comes from a manager instead, like base_height's height_command
  const takesNumber = schema.anyOf!.some((v) => v.type === "number" || v.type === "integer");
  const variants = schema.anyOf!.filter(
    (v) => (v.type !== "null" || offerNone) && !(v["x-tensor"] && takesNumber && tagOf(value) !== "$tensor"),
  );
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
        hertz={isTimeStep(path)}
      />
    );
  }
  // An untyped variant fits anything, so typed ones are tried first
  const typed = variants.findIndex((v) => Object.keys(v).length > 0 && matches(v, value));
  const index =
    typed >= 0
      ? typed
      : Math.max(
          0,
          variants.findIndex((v) => matches(v, value)),
        );
  const current = variants[index];
  // A one-line value has its kind picked at its end, like a unit; a form gets it above
  const inline =
    current.type !== "null" &&
    Boolean(
      current.enum ||
      current["x-ref"] ||
      current["x-tensor"] ||
      ["number", "integer", "string", "boolean"].includes(current.type ?? ""),
    );
  return (
    <div className={`any-of${inline ? " inline" : ""}`}>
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
  const { targets, open } = useContext(FormContext);
  const current = isPlainObject(value) ? String(value.$ref ?? "") : "";
  const fitting = targets.filter((t) => fitsRef(t, allowed));
  const missing = current && !targets.some((t) => t.id === current);
  const select = (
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
  if (!open || !current || missing) return select;
  return (
    <div className="ref-field">
      {select}
      <button className="icon-button" title={`Go to ${current}`} onClick={() => open(current)}>
        ↗
      </button>
    </div>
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
        <FnPicker
          category={category}
          value={name}
          placeholder="Pick a function…"
          onPick={(next) => (next === WRITE_YOUR_OWN ? writeNew() : pick(next))}
        />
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
      {info?.doc && <DocText text={info.doc} />}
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

/** A value class like NoisyValue, and its arguments. */
function ObjField({ name, value, onChange, path }: Omit<FieldProps, "schema"> & { name?: string }) {
  const { registry } = useContext(FormContext);
  const obj = isPlainObject(value) ? value : {};
  const cls = String(obj.$obj ?? name ?? "");
  const info = registry?.values[cls];
  if (!info) return <AnyInput value={value} onChange={onChange} />;
  return (
    <div className="fn-field">
      {info.doc && <DocText text={info.doc} />}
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

/**
 * What each box of a vector is, by the argument's name: a quaternion's are w, x, y and z,
 * which says which order it's in, and a position's are x, y and z.
 */
function tupleAxes(path: string, n: number): string[] | null {
  const name = path.slice(path.lastIndexOf(".") + 1).replace(/\[\d+\]$/, "");
  if (n === 4 && /quat|rotation/.test(name)) return ["w", "x", "y", "z"];
  if (n === 3 && /pos|lookat|offset|gravity|euler|vel|direction|target/.test(name)) return ["x", "y", "z"];
  if (n === 2 && /^res(olution)?$/.test(name)) return ["w", "h"];
  return null;
}

function TupleField({ items, value, onChange, path }: Omit<FieldProps, "schema"> & { items: Schema[] }) {
  const values = Array.isArray(value) ? value : [];
  const set = (i: number, v: unknown) => onChange(items.map((_, j) => (j === i ? v : (values[j] ?? 0))));
  const axes = tupleAxes(path, items.length);
  return (
    <div className="tuple">
      {items.map((item, i) =>
        // An untyped item is a number more often than not, like a (min, max) range
        Object.keys(item).length === 0 || item.type === "number" || item.type === "integer" ? (
          axes ? (
            <label key={i} className="tuple-cell" title={axes[i]}>
              <span className="axis">{axes[i]}</span>
              <NumberInput value={values[i]} onChange={(v) => set(i, v)} integer={item.type === "integer"} />
            </label>
          ) : (
            <NumberInput key={i} value={values[i]} onChange={(v) => set(i, v)} integer={item.type === "integer"} />
          )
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
    params[name] = { required: required.includes(name), schema: property, deprecated: property.deprecated };
  }
  // Required keys first
  const ordered = Object.fromEntries(
    Object.entries(params).sort(([, a], [, b]) => Number(b.required) - Number(a.required)),
  );
  return <ParamsForm params={ordered} args={object} onChange={onChange} path={path} />;
}

/** Renaming, changing and removing the items of a dict, keeping their order. */
function itemEdits(entries: [string, unknown][], onChange: (value: unknown) => void) {
  return {
    rename: (from: string, to: string) => {
      if (!to || to === from || entries.some(([k]) => k === to)) return `'${to}' is already here.`;
      onChange(Object.fromEntries(entries.map(([k, v]) => [k === from ? to : k, v])));
      return null;
    },
    setItem: (key: string, v: unknown) =>
      onChange(Object.fromEntries(entries.map(([k, old]) => [k, k === key ? v : old]))),
    remove: (key: string) => onChange(Object.fromEntries(entries.filter(([k]) => k !== key))),
  };
}

/** A dict of named items, like a reward manager's rewards. */
function MapField({ item, value, onChange, path }: Omit<FieldProps, "schema"> & { item: Schema }) {
  const { registry, targets } = useContext(FormContext);
  const entries = Object.entries(isPlainObject(value) ? value : {});
  const [newKey, setNewKey] = useState("");
  // Items with settings of their own get a card each; plain values a row
  const cards = item.type === "object" && Boolean(item.properties);
  const fnCategory = cards ? item.properties?.fn?.["x-fn"] : undefined;
  if (fnCategory) return <FnItemList category={fnCategory} {...{ item, value, onChange, path }} />;

  const { rename, setItem, remove } = itemEdits(entries, onChange);
  const add = () => {
    const key = newKey.trim();
    if (!key || entries.some(([k]) => k === key)) return;
    onChange({ ...Object.fromEntries(entries), [key]: defaultFor(item, registry, targets) });
    setNewKey("");
  };

  return (
    <div className={cards ? "map cards" : "map"}>
      {entries.map(([key, v]) =>
        cards ? (
          <div key={key} className="map-card">
            <div className="map-card-head">
              <RenameInput value={key} onRename={(to) => rename(key, to)} />
              <button className="icon-button" title={`Remove ${key}`} onClick={() => remove(key)}>
                ×
              </button>
            </div>
            <ValueField schema={item} value={v} onChange={(next) => setItem(key, next)} path={`${path}.${key}`} />
          </div>
        ) : (
          <div key={key} className="map-row">
            <RenameInput value={key} onRename={(to) => rename(key, to)} />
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
 * A dict of items that each hold a function, like rewards. Each is added by picking its
 * function, which is the choice that matters, and named after it, though it can be renamed.
 */
function FnItemList({
  item,
  category,
  value,
  onChange,
  path,
}: Omit<FieldProps, "schema"> & { item: Schema; category: string }) {
  const { registry, targets, code } = useContext(FormContext);
  const entries = Object.entries(isPlainObject(value) ? value : {});
  const { rename, setItem, remove } = itemEdits(entries, onChange);
  // The one item opened to show its settings
  const [open, setOpen] = useState<string | null>(null);

  const addFunction = (fn: string, extra: Record<string, unknown> = {}) => {
    const [key, added] = newItem(
      entries.map(([k]) => k),
      item,
      fn,
      extra,
      registry,
      targets,
    );
    onChange({ ...Object.fromEntries(entries), [key]: added });
    // Opened, since its settings are what's set next
    setOpen(key);
  };
  const pickToAdd = (choice: string, extra: Record<string, unknown>) => {
    if (choice !== WRITE_YOUR_OWN) return addFunction(choice, extra);
    const kind = FUNCTION_KINDS[category];
    if (kind) code?.open({ module: kind.module, category, create: true, onUse: (fn) => addFunction(fn, extra) });
  };

  const noun = FUNCTION_KINDS[category]?.noun;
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
                  const problem = rename(key, to);
                  if (!problem) setOpen(to);
                  return problem;
                }}
                onRemove={() => remove(key)}
              />
            ))}
          </div>
          <FnPicker
            className="map-add-fn"
            category={category}
            placeholder={`+ Add ${group.add}…`}
            onPick={(fn) => pickToAdd(fn, group.extra)}
          />
        </section>
      ))}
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
  onRename: (to: string) => string | null;
  onRemove: () => void;
}) {
  const { problems } = useContext(FormContext);
  const term = isPlainObject(value) ? value : {};
  // The function's plain settings, shown on the line where there's room for them
  const { short: fnName, summary } = itemFunction(value);
  const bad = problems.some((p) => p.where.startsWith(path));
  const weighted = Boolean(item.properties?.weight);
  const weight = term.weight;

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
          {/* The weight is on the line */}
          <ItemEditor {...{ name, item, value, path, onChange, onRename }} />
        </div>
      )}
    </div>
  );
}

/**
 * Everything about one item that holds a function, like a reward: its name, the function and
 * its arguments, then the item's own settings, like an observation's noise. Its weight is
 * a row only when asked for, where it isn't shown elsewhere.
 */
export function ItemEditor({
  name,
  item,
  value,
  path,
  onChange,
  onRename,
  withWeight = false,
}: {
  name: string;
  item: Schema;
  value: unknown;
  path: string;
  onChange: (value: unknown) => void;
  onRename: (to: string) => string | null;
  withWeight?: boolean;
}) {
  const term = isPlainObject(value) ? value : {};
  const timeouts = Boolean(item.properties?.time_out);
  const fnSchema = item.properties?.fn;
  // The function is a row of the form, and "params" is the old way of passing it arguments
  const apart = ["weight", "time_out", ...(fnSchema ? ["fn", "params"] : [])].filter((k) => item.properties?.[k]);
  const kept = Object.fromEntries(Object.entries(term).filter(([k]) => apart.includes(k)));
  const rest = Object.fromEntries(Object.entries(term).filter(([k]) => !apart.includes(k)));
  const unused = UNUSED_ITEM_SETTINGS[item.title ?? ""] ?? [];
  const properties = Object.fromEntries(
    Object.entries(item.properties ?? {}).filter(([k]) => !apart.includes(k) && !(unused.includes(k) && !(k in term))),
  );
  const settings: Schema = { ...item, properties, required: (item.required ?? []).filter((r) => !apart.includes(r)) };
  // Like "Observation settings", for ObservationConfig
  const noun = itemNoun(item.title ?? "item");
  const settingsTitle = `${noun.charAt(0).toUpperCase()}${noun.slice(1)} settings`;

  return (
    <>
      <Row label="name">
        <RenameInput value={name} onRename={onRename} />
      </Row>
      {withWeight && item.properties?.weight && (
        <Row label="weight" hint="Positive to reward it, negative to penalise it">
          <NumberInput value={term.weight} onChange={(w) => onChange({ ...term, weight: w })} />
        </Row>
      )}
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
              Object.entries(properties).map(([k, s]) => [
                k,
                { required: (settings.required ?? []).includes(k), schema: s },
              ]),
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
    </>
  );
}
