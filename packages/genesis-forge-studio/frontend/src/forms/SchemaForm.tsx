// Forms for a spec's values. The registry makes a JSON Schema from the code's type hints, and each
// value gets the field its schema asks for.
import { useContext, useState } from "react";
import type { ParamInfo, Schema } from "../shared/api";
import { FnPicker } from "./FnPicker";
import { itemFunction, itemNoun, newItem } from "../pages/items";
import { FieldLabelContext, FormContext, partLabel, useFieldLabel, WRITE_YOUR_OWN } from "./formContext";
import { AnyInput, DocText, NoisyNumber, NumberInput, RenameInput, Row } from "./inputs";
import { KeptLinksField, NamesField, perNameShape, PerNameValues } from "./NameFields";
import {
  capitalize,
  defaultFor,
  filterKeys,
  fitsRef,
  humanize,
  isPlainObject,
  matches,
  moduleOf,
  problemsAt,
  renameKey,
  tagOf,
  variantLabel,
  withArticle,
} from "../shared/spec";
import { FUNCTION_KINDS } from "../code/templates";

/** Show up to this many unset settings, dimmed. Hide them behind a button if there are more. */
const MAX_UNSET_SHOWN = 8;

/** Settings people almost never change. The form leaves them out, and a spec that sets them keeps its values. */
const NOT_SHOWN = new Set(["logging_enabled", "logging_tag"]);
/** Arguments to hide when the class also takes one of these instead, which gives it the same thing */
const REPLACED_BY: Record<string, string[]> = {
  entity: ["actuator_manager"],
  dofs_idx: ["actuator_manager"],
};
/** Settings of an item that nothing reads, by the name of the item's config class */
const UNUSED_ITEM_SETTINGS: Record<string, string[]> = { ObservationConfig: ["description", "units"] };

/** The types whose field fits on one line */
const ONE_LINE_TYPES = ["number", "integer", "string", "boolean"];

/** The kind of names a value lists. Its schema only says it's a list of strings, so this goes by its path. */
function namesKindAt(path: string): "joint" | "link" | null {
  const isJoints = /(^|\.)(joint_names|actuator_joints)$/.test(path);
  if (isJoints) return "joint";
  const isLinks = /(^|\.)links?_names$/.test(path);
  return isLinks ? "link" : null;
}

/** Whether the value at a path is a time step in seconds. Its field shows the rate in Hz too. */
const isTimeStep = (path: string) => /(^|\.)dt$/.test(path);

const isNumeric = (schema: Schema) => schema.type === "number" || schema.type === "integer";
const isNullType = (schema: Schema) => schema.type === "null";
const isStringList = (schema: Schema) => schema.type === "array" && schema.items?.type === "string";

interface FieldProps {
  schema: Schema;
  value: unknown;
  onChange: (value: unknown) => void;
  /** Where the server reports this value's problems, like "managers[2] (actions).scale" */
  path: string;
}

/** The props of a field that takes one part of the schema, or nothing from it */
type PartFieldProps = Omit<FieldProps, "schema">;

/** Whether None is a choice of its own, because removing the value gives a different default. */
interface NoneChoice {
  offerNone?: boolean;
}

/** The field for a value. */
export function ValueField({ schema, value, onChange, path, offerNone }: FieldProps & NoneChoice) {
  const label = useFieldLabel();
  const field = { value, onChange, path };
  const variants = schema.anyOf ?? [];

  // Check the path first. Only the path says that a list of strings holds joint or link names.
  const isKeptLinks = /(^|\.)links_to_keep$/.test(path);
  if (isKeptLinks) return <KeptLinksField value={value} onChange={onChange} />;
  const namesKind = namesKindAt(path);
  const takesNames = isStringList(schema) || variants.some(isStringList);
  if (namesKind && takesNames) {
    const nullable = variants.some(isNullType);
    return <NamesField kind={namesKind} value={value} onChange={onChange} nullable={nullable} />;
  }

  // Next, the values that can be set for every joint at once, or for each joint
  const shape = perNameShape(schema);
  const isList = Array.isArray(value);
  if (shape?.perName && (shape.cell === "range" || !isList)) {
    return <PerNameValues cell={shape.cell} value={value} onChange={onChange} />;
  }
  if (shape?.cell === "noisy" && !isList) return <NoisyNumber value={value} onChange={onChange} />;

  if (variants.length > 1) return <AnyOfField schema={schema} offerNone={offerNone} {...field} />;
  if (variants.length === 1) return <ValueField schema={variants[0]} {...field} />;

  // A tagged value gets the field for its tag, whatever the schema says
  const tag = tagOf(value);
  if (tag === "$ref" || schema["x-ref"]) {
    return <RefField allowed={schema["x-ref"] ?? []} value={value} onChange={onChange} />;
  }
  if (tag === "$fn" || tag === "$code" || schema["x-fn"]) {
    return <FnField category={schema["x-fn"] ?? "any"} {...field} />;
  }
  if (tag === "$obj" || schema["x-obj"]) return <ObjField name={schema["x-obj"]} {...field} />;
  if (tag === "$tensor" || schema["x-tensor"]) return <TensorField value={value} onChange={onChange} />;

  if (schema.enum) {
    return (
      <select
        className="input"
        aria-label={label}
        value={JSON.stringify(value)}
        onChange={(event) => onChange(JSON.parse(event.target.value))}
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
      return (
        <NumberInput value={value} onChange={onChange} integer={schema.type === "integer"} hertz={isTimeStep(path)} />
      );
    case "string":
      return (
        <input
          className="input"
          aria-label={label}
          value={String(value ?? "")}
          onChange={(event) => onChange(event.target.value)}
        />
      );
    case "boolean":
      return (
        <label className="toggle">
          <input
            type="checkbox"
            aria-label={label}
            checked={Boolean(value)}
            onChange={(event) => onChange(event.target.checked)}
          />
          {value ? "yes" : "no"}
        </label>
      );
    case "null":
      return <span className="muted">none</span>;
    case "array":
      if (schema.prefixItems) return <TupleField items={schema.prefixItems} {...field} />;
      return <ListField item={schema.items ?? {}} {...field} />;
    case "object": {
      if (schema.properties) return <ObjectField schema={schema} {...field} />;
      const item = typeof schema.additionalProperties === "object" ? schema.additionalProperties : {};
      return <MapField item={item} {...field} />;
    }
    default:
      return <AnyInput value={value} onChange={onChange} />;
  }
}

/** The problems the server found at exactly this path. */
export function Problems({ path }: { path: string }) {
  const { problems } = useContext(FormContext);
  const problemsHere = problemsAt(problems, path);
  if (!problemsHere.length) return null;
  return (
    <ul className="field-problems">
      {problemsHere.map((problem, index) => (
        <li key={index}>{problem.message}</li>
      ))}
    </ul>
  );
}

/** What the button that shows and hides the unset settings says. */
function moreSettingsLabel(hiddenCount: number, isExpanded: boolean): string {
  if (isExpanded) return "Fewer settings";
  if (hiddenCount === 1) return "1 more setting, at its default";
  return `${hiddenCount} more settings, at their defaults`;
}

/**
 * The arguments of a class, one row each. An argument that isn't set shows its default, and you
 * click it to set it. Arguments the class doesn't take are shown too, so you can remove them.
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
  const [showAll, setShowAll] = useState(false);

  const setArg = (name: string, value: unknown) => onChange({ ...args, [name]: value });
  const unsetArg = (name: string) => onChange(filterKeys(args, (key) => key !== name));

  /** Whether the form offers an argument that isn't set. */
  const isOffered = (name: string, param: ParamInfo) => {
    if (param.deprecated) return false;
    const isReplaced = REPLACED_BY[name]?.some((replacement) => replacement in params);
    if (isReplaced) return false;
    // Code passes tensors, like a command manager's command. They are hard to type, so an
    // optional one is shown only once it's set.
    const variants = param.schema.anyOf ?? [param.schema];
    const isOnlyTensor = variants.every((variant) => variant["x-tensor"] || isNullType(variant));
    return param.required || !isOnlyTensor;
  };
  const entries = Object.entries(params).filter(
    ([name, param]) => !NOT_SHOWN.has(name) && (name in args || isOffered(name, param)),
  );
  const unknownNames = Object.keys(args).filter((name) => !(name in params));

  // A few unset settings are shown dimmed, as a reminder that they exist. Many are hidden behind a button.
  const isAlwaysShown = ([name, param]: [string, ParamInfo]) =>
    name in args || param.required || problems.some((problem) => problem.where.startsWith(`${path}.${name}`));
  const alwaysShown = entries.filter(isAlwaysShown);
  const unsetCount = entries.length - alwaysShown.length;
  const canHide = unsetCount > MAX_UNSET_SHOWN;
  const visible = canHide && !showAll ? alwaysShown : entries;

  return (
    <div className="params">
      <Problems path={path} />
      {visible.map(([name, param]) => {
        const label = humanize(name);
        const isSet = name in args;
        const hasDefault = param.default !== undefined && param.default !== null;
        const defaultText = hasDefault ? JSON.stringify(param.default) : "not set";
        const startValue = () =>
          hasDefault ? structuredClone(param.default) : defaultFor(param.schema, registry, targets);
        return (
          <div key={name} className={`param${isSet ? "" : " unset"}`}>
            <div
              className={`param-name${param.doc ? " documented" : ""}`}
              title={param.doc ? `${name}: ${param.doc.replace(/`/g, "")}` : name}
            >
              <span>{label}</span>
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
              {isSet ? (
                <div className="param-row">
                  <div className="param-control">
                    <FieldLabelContext.Provider value={label}>
                      <ValueField
                        schema={param.schema}
                        offerNone={hasDefault}
                        value={args[name]}
                        onChange={(value) => setArg(name, value)}
                        path={`${path}.${name}`}
                      />
                    </FieldLabelContext.Provider>
                  </div>
                  {param.required ? (
                    // Takes the button's place, so this field is as wide as the others
                    <span className="icon-slot" />
                  ) : (
                    <button
                      className="icon-button"
                      title="Back to the default"
                      aria-label={`Set ${label} back to the default`}
                      onClick={() => unsetArg(name)}
                    >
                      ×
                    </button>
                  )}
                </div>
              ) : (
                <button
                  className="unset-value"
                  title="Set it"
                  aria-label={param.required ? `Set ${label}, required` : `Set ${label}, default ${defaultText}`}
                  onClick={() => setArg(name, startValue())}
                >
                  {param.required ? (
                    <span className="bad">required, click to set</span>
                  ) : (
                    <>
                      <span className="mono">{defaultText}</span>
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
      {unknownNames.map((name) => (
        <div key={name} className="param">
          <div className="param-name">
            <span className="mono bad" title="Not an argument of this class">
              {name}
            </span>
          </div>
          <div className="param-value">
            <div className="param-row">
              <div className="param-control">
                <AnyInput label={name} value={args[name]} onChange={(value) => setArg(name, value)} />
              </div>
              <button
                className="icon-button"
                title="Remove"
                aria-label={`Remove ${name}`}
                onClick={() => unsetArg(name)}
              >
                ×
              </button>
            </div>
            <Problems path={`${path}.${name}`} />
          </div>
        </div>
      ))}
      {canHide && (
        <button className="more-settings" onClick={() => setShowAll(!showAll)} aria-expanded={showAll}>
          {moreSettingsLabel(unsetCount, showAll)}
        </button>
      )}
    </div>
  );
}

/** Which variant a value is, or the first if it fits none. */
function variantIndexOf(variants: Schema[], value: unknown): number {
  // A variant with no type fits any value, so try the others first
  const typedIndex = variants.findIndex((variant) => Object.keys(variant).length > 0 && matches(variant, value));
  if (typedIndex !== -1) return typedIndex;
  const anyIndex = variants.findIndex((variant) => matches(variant, value));
  return Math.max(0, anyIndex);
}

/** Whether a schema's field fits on one line. */
function isOneLine(schema: Schema): boolean {
  if (schema.type === "null") return false;
  if (schema.enum || schema["x-ref"] || schema["x-tensor"]) return true;
  return schema.type !== undefined && ONE_LINE_TYPES.includes(schema.type);
}

/** A value that can be one of several types: a menu of the types, and the field for the current one. */
function AnyOfField({ schema, value, onChange, path, offerNone = false }: FieldProps & NoneChoice) {
  const { registry, targets } = useContext(FormContext);
  const label = useFieldLabel();
  const allVariants = schema.anyOf ?? [];

  // None is usually the default, which you get by removing the value. List it only when it means
  // something else, or when it's the current value.
  const listsNone = allVariants.some(isNullType) && (value === null || offerNone);
  // A tensor in a spec is a constant, so a number does the same job. Leave the tensor out when a
  // number is allowed, unless the value is already a tensor.
  const hidesTensor = allVariants.some(isNumeric) && tagOf(value) !== "$tensor";
  const variants = allVariants.filter((variant) => {
    if (variant.type === "null") return listsNone;
    return !(variant["x-tensor"] && hidesTensor);
  });
  if (variants.length === 1) {
    return <ValueField schema={variants[0]} value={value} onChange={onChange} path={path} />;
  }

  // "A number or None" is a number field that you can clear
  const numberVariant = variants.find(isNumeric);
  if (listsNone && variants.length === 2 && numberVariant) {
    return (
      <NumberInput
        value={value}
        onChange={onChange}
        integer={numberVariant.type === "integer"}
        onClear={() => onChange(null)}
        empty={schema["x-none-label"] ?? "None"}
        hertz={isTimeStep(path)}
      />
    );
  }

  const currentIndex = variantIndexOf(variants, value);
  const current = variants[currentIndex];
  // The menu goes after a one-line field, like a unit, and above a bigger one
  const layout = isOneLine(current) ? "any-of inline" : "any-of";
  return (
    <div className={layout}>
      <select
        className="input variant"
        aria-label={partLabel(label, "type")}
        value={currentIndex}
        onChange={(event) => {
          const picked = variants[Number(event.target.value)];
          onChange(defaultFor(picked, registry, targets));
        }}
      >
        {variants.map((variant, index) => (
          <option key={index} value={index}>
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

/** A $ref, picked from the things in the spec that fit, with a button that goes to the one picked. */
function RefField({
  allowed,
  value,
  onChange,
}: {
  /** The classes the $ref may point to. Empty allows any. */
  allowed: string[];
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const { targets, open } = useContext(FormContext);
  const label = useFieldLabel();
  const currentId = isPlainObject(value) ? String(value.$ref ?? "") : "";
  const fitting = targets.filter((target) => fitsRef(target, allowed));
  const isMissing = currentId !== "" && !targets.some((target) => target.id === currentId);
  const select = (
    <select
      className="input ref"
      aria-label={label}
      value={currentId}
      onChange={(event) => onChange({ $ref: event.target.value })}
    >
      {!currentId && <option value="">Pick one…</option>}
      {isMissing && <option value={currentId}>{currentId} (missing)</option>}
      {fitting.map((target) => (
        <option key={target.id} value={target.id}>
          → {target.id}
          {target.about && ` · ${target.about}`}
        </option>
      ))}
    </select>
  );
  if (!open || !currentId || isMissing) return select;
  return (
    <div className="ref-field">
      {select}
      <button
        className="icon-button"
        title={`Go to ${currentId}`}
        aria-label={`Go to ${currentId}`}
        onClick={() => open(currentId)}
      >
        ↗
      </button>
    </div>
  );
}

/** An MDP function, picked from the ones of its category, and its arguments. */
function FnField({
  category,
  value,
  onChange,
  path,
  flat = false,
}: PartFieldProps & {
  category: string;
  /** Show the function as a labelled row, and its arguments as rows below it */
  flat?: boolean;
}) {
  const { registry, code } = useContext(FormContext);
  const fnValue = isPlainObject(value) ? value : {};
  const isCode = tagOf(fnValue) === "$code";
  if (isCode) {
    return (
      <div className="code-value" title="Python that the builder can't edit">
        <span className="kind">code</span> <span className="mono">{String(fnValue.$code)}</span>
      </div>
    );
  }

  const name = String(fnValue.$fn ?? "");
  const args = isPlainObject(fnValue.args) ? fnValue.args : {};
  const info = registry?.functions[name];
  const hasParams = info !== undefined && Object.keys(info.params).length > 0;

  // A function without arguments has no `args` key
  const setArgs = (newArgs: Record<string, unknown>) => {
    const hasArgs = Object.keys(newArgs).length > 0;
    onChange(hasArgs ? { ...fnValue, args: newArgs } : { $fn: name });
  };
  const pickFunction = (newName: string) => {
    // Keep the arguments that the new function also takes
    const newParams = registry?.functions[newName]?.params ?? {};
    const keptArgs = filterKeys(args, (key) => key in newParams);
    const hasArgs = Object.keys(keptArgs).length > 0;
    onChange(hasArgs ? { $fn: newName, args: keptArgs } : { $fn: newName });
  };

  // You can write your own function only for the kinds that have a template
  const kind = FUNCTION_KINDS[category];
  const module = moduleOf(name);
  const isYours = Boolean(code?.modules.includes(module));
  const writeNew = () => {
    if (kind) code?.open({ module: kind.module, category, create: true, onUse: pickFunction });
  };

  const picker = (
    <>
      <div className="fn-pick">
        <FnPicker
          category={category}
          value={name}
          placeholder="Pick a function…"
          onPick={(choice) => (choice === WRITE_YOUR_OWN ? writeNew() : pickFunction(choice))}
        />
        {isYours && kind && (
          <button
            className="button secondary"
            title={`Edit ${module}.py`}
            onClick={() => code?.open({ module, category, fn: name, args, onUse: pickFunction })}
          >
            Edit code
          </button>
        )}
      </div>
      {info?.doc && <DocText text={info.doc} />}
    </>
  );
  const argsForm = hasParams && (
    <ParamsForm params={info.params} args={args} path={`${path}.args`} onChange={setArgs} />
  );
  if (flat) {
    return (
      <>
        <Row label="function">{picker}</Row>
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

/** An instance of a value class, like NoisyValue, and its arguments. */
function ObjField({ name, value, onChange, path }: PartFieldProps & { name?: string }) {
  const { registry } = useContext(FormContext);
  const objValue = isPlainObject(value) ? value : {};
  const className = String(objValue.$obj ?? name ?? "");
  const info = registry?.values[className];
  if (!info) return <AnyInput value={value} onChange={onChange} />;
  return (
    <div className="fn-field">
      {info.doc && <DocText text={info.doc} />}
      <ParamsForm
        params={info.params}
        args={isPlainObject(objValue.args) ? objValue.args : {}}
        path={`${path}.args`}
        onChange={(args) => onChange({ $obj: className, args })}
      />
    </div>
  );
}

/** A tensor's values, and whether to repeat them for every environment. */
function TensorField({ value, onChange }: { value: unknown; onChange: (value: unknown) => void }) {
  const tensor = isPlainObject(value) ? value : { $tensor: [0] };
  return (
    <div className="tensor-field">
      <AnyInput value={tensor.$tensor} onChange={(newValues) => onChange({ ...tensor, $tensor: newValues })} />
      <label className="toggle" title="One copy for every environment, shaped (num_envs, …)">
        <input
          type="checkbox"
          checked={Boolean(tensor.per_env)}
          onChange={(event) => onChange({ ...tensor, per_env: event.target.checked })}
        />
        per env
      </label>
    </div>
  );
}

/** The arguments whose numbers have names, by how many numbers they have and a pattern for their name */
const TUPLE_AXES = [
  { length: 4, names: /quat|rotation/, axes: ["w", "x", "y", "z"] },
  { length: 3, names: /pos|lookat|offset|gravity|euler|vel|direction|target/, axes: ["x", "y", "z"] },
  { length: 2, names: /^res(olution)?$/, axes: ["w", "h"] },
];

/** The name of each number of a vector, like x, y and z for a position. Null if they have none. */
function tupleAxes(path: string, length: number): string[] | null {
  const lastPart = path.slice(path.lastIndexOf(".") + 1);
  const name = lastPart.replace(/\[\d+\]$/, "");
  const known = TUPLE_AXES.find((entry) => entry.length === length && entry.names.test(name));
  return known?.axes ?? null;
}

/** A list with a fixed number of values, like a position or a (min, max) range. */
function TupleField({ items, value, onChange, path }: PartFieldProps & { items: Schema[] }) {
  const label = useFieldLabel();
  const values = Array.isArray(value) ? value : [];
  const axes = tupleAxes(path, items.length);

  const setValue = (index: number, newValue: unknown) =>
    onChange(items.map((_, other) => (other === index ? newValue : (values[other] ?? 0))));

  return (
    <div className="tuple">
      {items.map((item, index) => {
        const itemLabel = partLabel(label, axes?.[index] ?? index + 1);
        // An item with no type is usually a number, like the ones of a (min, max) range
        const isUntyped = Object.keys(item).length === 0;
        const isNumber = isUntyped || isNumeric(item);
        if (!isNumber) {
          return (
            <FieldLabelContext.Provider key={index} value={itemLabel}>
              <ValueField
                schema={item}
                value={values[index]}
                onChange={(newValue) => setValue(index, newValue)}
                path={`${path}[${index}]`}
              />
            </FieldLabelContext.Provider>
          );
        }
        const input = (
          <NumberInput
            key={index}
            label={itemLabel}
            value={values[index]}
            onChange={(newValue) => setValue(index, newValue)}
            integer={item.type === "integer"}
          />
        );
        if (!axes) return input;
        return (
          <label key={index} className="tuple-cell" title={axes[index]}>
            <span className="axis">{axes[index]}</span>
            {input}
          </label>
        );
      })}
    </div>
  );
}

/** A list of any length, with buttons to add and remove values. */
function ListField({ item, value, onChange, path }: PartFieldProps & { item: Schema }) {
  const { registry, targets } = useContext(FormContext);
  const label = useFieldLabel();
  const values = Array.isArray(value) ? value : [];

  const setValue = (index: number, newValue: unknown) =>
    onChange(values.map((oldValue, other) => (other === index ? newValue : oldValue)));
  const removeValue = (index: number) => onChange(values.filter((_, other) => other !== index));

  return (
    <div className="list">
      {values.map((itemValue, index) => {
        const itemLabel = partLabel(label, index + 1);
        return (
          <div key={index} className="param-row">
            <div className="param-control">
              <FieldLabelContext.Provider value={itemLabel}>
                <ValueField
                  schema={item}
                  value={itemValue}
                  onChange={(newValue) => setValue(index, newValue)}
                  path={`${path}[${index}]`}
                />
              </FieldLabelContext.Provider>
            </div>
            <button
              className="icon-button"
              title="Remove"
              aria-label={`Remove ${itemLabel}`}
              onClick={() => removeValue(index)}
            >
              ×
            </button>
          </div>
        );
      })}
      <button className="add-button" onClick={() => onChange([...values, defaultFor(item, registry, targets)])}>
        + Add
      </button>
    </div>
  );
}

/** A dict with fixed keys (a TypedDict), as a form with the required keys first. */
function ObjectField({ schema, value, onChange, path }: FieldProps) {
  const args = isPlainObject(value) ? value : {};
  const properties = schema.properties ?? {};
  const requiredKeys = schema.required ?? [];
  const holdsFunction = Boolean(properties.fn);

  const params: [string, ParamInfo][] = [];
  for (const [name, property] of Object.entries(properties)) {
    // A function's arguments belong in `fn`, so the deprecated `params` key isn't offered
    if (name === "params" && holdsFunction) continue;
    const required = requiredKeys.includes(name);
    params.push([name, { required, schema: property, deprecated: property.deprecated }]);
  }
  params.sort(([, first], [, second]) => Number(second.required) - Number(first.required));

  return <ParamsForm params={Object.fromEntries(params)} args={args} onChange={onChange} path={path} />;
}

/** Functions that rename, change and remove the items of a dict. The items keep their order. */
function itemEdits(items: Record<string, unknown>, onChange: (value: unknown) => void) {
  return {
    /** Returns null, or the reason the name is refused */
    rename: (from: string, to: string) => {
      const isTaken = Object.keys(items).includes(to);
      if (!to || isTaken) return `'${to}' is already here.`;
      onChange(renameKey(items, from, to));
      return null;
    },
    setItem: (key: string, value: unknown) => onChange({ ...items, [key]: value }),
    remove: (key: string) => onChange(filterKeys(items, (other) => other !== key)),
  };
}

/** A dict whose keys you choose, like values by name. */
function MapField({ item, value, onChange, path }: PartFieldProps & { item: Schema }) {
  const { registry, targets } = useContext(FormContext);
  const [newKey, setNewKey] = useState("");
  const items = isPlainObject(value) ? value : {};

  // Items with settings of their own get a card each. Plain values get a row.
  const hasCards = item.type === "object" && Boolean(item.properties);
  const fnCategory = hasCards ? item.properties?.fn?.["x-fn"] : undefined;
  if (fnCategory) {
    return <FnItemList category={fnCategory} item={item} value={value} onChange={onChange} path={path} />;
  }

  const { rename, setItem, remove } = itemEdits(items, onChange);
  const newName = newKey.trim();
  const add = () => {
    const isTaken = Object.keys(items).includes(newName);
    if (!newName || isTaken) return;
    onChange({ ...items, [newName]: defaultFor(item, registry, targets) });
    setNewKey("");
  };
  const newKeyHint = hasCards ? "new name" : "new key";

  return (
    <div className={hasCards ? "map cards" : "map"}>
      {Object.entries(items).map(([key, itemValue]) => {
        const nameInput = (
          <RenameInput label={hasCards ? "Name" : "Key"} value={key} onRename={(to) => rename(key, to)} />
        );
        const removeButton = (
          <button
            className="icon-button"
            title={`Remove ${key}`}
            aria-label={`Remove ${key}`}
            onClick={() => remove(key)}
          >
            ×
          </button>
        );
        const valueField = (
          <FieldLabelContext.Provider value={key}>
            <ValueField
              schema={item}
              value={itemValue}
              onChange={(newValue) => setItem(key, newValue)}
              path={`${path}.${key}`}
            />
          </FieldLabelContext.Provider>
        );
        if (hasCards) {
          return (
            <div key={key} className="map-card">
              <div className="map-card-head">
                {nameInput}
                {removeButton}
              </div>
              {valueField}
            </div>
          );
        }
        return (
          <div key={key} className="map-row">
            {nameInput}
            <div className="param-control">{valueField}</div>
            {removeButton}
          </div>
        );
      })}
      <div className="map-add">
        <input
          className="input mono"
          aria-label={capitalize(newKeyHint)}
          placeholder={newKeyHint}
          value={newKey}
          onChange={(event) => setNewKey(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") add();
          }}
        />
        <button className="add-button" onClick={add} disabled={!newName}>
          + Add
        </button>
      </div>
    </div>
  );
}

/** A section of a list of items, with its own button to add one. */
interface ItemSection {
  title: string | null;
  doc: string | null;
  /** What the button adds, like "a reward" */
  adds: string;
  entries: [string, unknown][];
  /** The keys a new item in this section starts with, besides its function */
  extra: Record<string, unknown>;
}

/**
 * The sections of a list of items. Terminations have two, because an item's `time_out` flag says
 * whether it ends the episode as a failure. Other items are all in one section.
 */
function itemSections(item: Schema, category: string, items: Record<string, unknown>): ItemSection[] {
  const entries = Object.entries(items);
  if (item.properties?.time_out) {
    const isTimeout = (value: unknown) => isPlainObject(value) && value.time_out === true;
    return [
      {
        title: "Terminations",
        doc: "End the episode as a failure, like falling over, which training learns to avoid.",
        adds: "a termination",
        entries: entries.filter(([, value]) => !isTimeout(value)),
        extra: {},
      },
      {
        title: "Timeouts",
        doc: "End the episode without it being a failure, like running out of time, so training doesn't learn to avoid it.",
        adds: "a timeout",
        entries: entries.filter(([, value]) => isTimeout(value)),
        extra: { time_out: true },
      },
    ];
  }
  const noun = FUNCTION_KINDS[category]?.noun;
  if (!noun) return [{ title: null, doc: null, adds: "one", entries, extra: {} }];
  return [{ title: `${capitalize(noun)}s`, doc: null, adds: withArticle(noun), entries, extra: {} }];
}

/**
 * A dict of items that each hold a function, like rewards. You add an item by picking its
 * function. The item is named after the function, and you can rename it.
 */
function FnItemList({ item, category, value, onChange, path }: PartFieldProps & { item: Schema; category: string }) {
  const { registry, targets, code } = useContext(FormContext);
  // The name of the item whose settings are shown
  const [openItem, setOpenItem] = useState<string | null>(null);
  const items = isPlainObject(value) ? value : {};
  const { rename, setItem, remove } = itemEdits(items, onChange);
  const sections = itemSections(item, category, items);

  const addFunction = (fnName: string, extra: Record<string, unknown>) => {
    const [key, added] = newItem(Object.keys(items), item, fnName, extra, registry, targets);
    onChange({ ...items, [key]: added });
    // Show the new item's settings, since you usually set them next
    setOpenItem(key);
  };
  const addChoice = (choice: string, extra: Record<string, unknown>) => {
    if (choice !== WRITE_YOUR_OWN) {
      addFunction(choice, extra);
      return;
    }
    const kind = FUNCTION_KINDS[category];
    if (!kind) return;
    code?.open({ module: kind.module, category, create: true, onUse: (fnName) => addFunction(fnName, extra) });
  };
  const renameItem = (from: string, to: string) => {
    const problem = rename(from, to);
    if (!problem) setOpenItem(to);
    return problem;
  };

  const hasTitles = sections[0].title !== null;
  return (
    <div className={`term-groups${hasTitles ? " sectioned" : ""}`}>
      {sections.map((section) => (
        <section key={section.title ?? "all"} className="term-group">
          {section.title && (
            <header className="term-group-head">
              <h4>
                {section.title}
                <span className="term-count">{section.entries.length}</span>
              </h4>
              {section.doc && <p className="muted small">{section.doc}</p>}
            </header>
          )}
          <div className="terms">
            {section.entries.map(([key, itemValue]) => (
              <Term
                key={key}
                name={key}
                item={item}
                value={itemValue}
                path={`${path}.${key}`}
                open={openItem === key}
                onToggle={() => setOpenItem(openItem === key ? null : key)}
                onChange={(newValue) => setItem(key, newValue)}
                onRename={(to) => renameItem(key, to)}
                onRemove={() => remove(key)}
              />
            ))}
          </div>
          <FnPicker
            className="map-add-fn"
            category={category}
            placeholder={`+ Add ${section.adds}…`}
            onPick={(choice) => addChoice(choice, section.extra)}
          />
        </section>
      ))}
    </div>
  );
}

interface ItemProps {
  name: string;
  /** The schema of the item */
  item: Schema;
  value: unknown;
  path: string;
  onChange: (value: unknown) => void;
  /** Renames the item. Returns null, or the reason the new name is refused. */
  onRename: (to: string) => string | null;
}

/**
 * One line for an item that holds a function, like a reward, with its name and weight. The line
 * opens to show the function and the item's settings.
 */
function Term({
  open,
  onToggle,
  onRemove,
  ...itemProps
}: ItemProps & { open: boolean; onToggle: () => void; onRemove: () => void }) {
  const { problems } = useContext(FormContext);
  const { name, item, value, path, onChange } = itemProps;
  const term = isPlainObject(value) ? value : {};
  const { short: fnName, summary } = itemFunction(value);
  const hasProblems = problems.some((problem) => problem.where.startsWith(path));
  const hasWeight = Boolean(item.properties?.weight);

  return (
    <div className={`term${open ? " open" : ""}`}>
      <div className={`term-row${hasWeight ? "" : " unweighted"}`}>
        <button className="term-toggle" onClick={onToggle} aria-expanded={open}>
          <span className="term-caret" aria-hidden>
            ▸
          </span>
          <span className="term-name">{name}</span>
          {fnName && fnName !== name && <span className="term-fn">{fnName}</span>}
          {summary && <span className="term-args">{summary}</span>}
          {hasProblems && (
            <span className="dot status-failed" role="img" aria-label="Has problems" title="Has problems" />
          )}
        </button>
        {hasWeight && (
          <div className="term-weight" title="Weight">
            <NumberInput
              label={`Weight of ${name}`}
              value={term.weight}
              onChange={(weight) => onChange({ ...term, weight })}
            />
          </div>
        )}
        <button className="icon-button" title={`Remove ${name}`} aria-label={`Remove ${name}`} onClick={onRemove}>
          ×
        </button>
      </div>
      {open && (
        <div className="term-body">
          <ItemEditor {...itemProps} />
        </div>
      )}
    </div>
  );
}

/**
 * The settings of one item that holds a function, like a reward: its name, its function and the
 * function's arguments, then the item's own settings, like an observation's noise.
 */
export function ItemEditor({
  name,
  item,
  value,
  path,
  onChange,
  onRename,
  withWeight = false,
}: ItemProps & {
  /** Add a row for the weight, where the page doesn't show the weight elsewhere */
  withWeight?: boolean;
}) {
  const term = isPlainObject(value) ? value : {};
  const properties = item.properties ?? {};
  const fnSchema = properties.fn;

  // These keys have rows of their own, or are shown elsewhere. The function's arguments belong in
  // `fn`, so the deprecated `params` key isn't offered.
  const separateKeys = ["weight", "time_out", ...(fnSchema ? ["fn", "params"] : [])].filter((key) => properties[key]);
  const isSeparate = (key: string) => separateKeys.includes(key);
  const separateArgs = filterKeys(term, isSeparate);
  const settingArgs = filterKeys(term, (key) => !isSeparate(key));

  const unusedKeys = UNUSED_ITEM_SETTINGS[item.title ?? ""] ?? [];
  const isHidden = (key: string) => unusedKeys.includes(key) && !(key in term);
  const settings = filterKeys(properties, (key) => !isSeparate(key) && !isHidden(key));
  const settingParams = Object.entries(settings).map(([key, schema]): [string, ParamInfo] => {
    const required = (item.required ?? []).includes(key);
    return [key, { required, schema }];
  });
  // Like "Observation settings" for ObservationConfig
  const settingsTitle = `${capitalize(itemNoun(item.title ?? "item"))} settings`;

  const setSection = (section: string) => {
    const { time_out: _, ...others } = term;
    onChange(section === "timeout" ? { ...others, time_out: true } : others);
  };

  return (
    <>
      <Row label="name">
        <RenameInput value={name} onRename={onRename} />
      </Row>
      {withWeight && properties.weight && (
        <Row label="weight" hint="Positive to reward it, negative to penalise it">
          <NumberInput value={term.weight} onChange={(weight) => onChange({ ...term, weight })} />
        </Row>
      )}
      {properties.time_out && (
        <Row label="section" hint="Whether it ends the episode as a failure, or as a timeout">
          <select
            className="input"
            aria-label="Section"
            value={term.time_out === true ? "timeout" : "termination"}
            onChange={(event) => setSection(event.target.value)}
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
          onChange={(fn) => onChange({ ...term, fn })}
          path={`${path}.fn`}
          flat
        />
      )}
      {settingParams.length > 0 && (
        <>
          {fnSchema && <h4 className="term-subhead">{settingsTitle}</h4>}
          <ParamsForm
            params={Object.fromEntries(settingParams)}
            args={settingArgs}
            path={path}
            onChange={(newArgs) => onChange({ ...newArgs, ...separateArgs })}
          />
        </>
      )}
      {separateKeys.map((key) => (
        <Problems key={key} path={`${path}.${key}`} />
      ))}
    </>
  );
}
