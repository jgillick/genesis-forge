import { AnyInput } from "./AnyInput";
import { AnyOfField } from "./AnyOfField";
import { EnumField } from "./EnumField";
import { FnField } from "./FnField";
import { IterationsField } from "./IterationsField";
import { KeptLinksField } from "./KeptLinksField";
import { ListField } from "./ListField";
import { MapField } from "./MapField";
import { NameField } from "./NameField";
import { NamesField } from "./NamesField";
import { NoisyNumber } from "./NoisyNumber";
import { NumberInput } from "./NumberInput";
import { ObjField } from "./ObjField";
import { ObjectField } from "./ObjectField";
import { PerNameValues } from "./PerNameValues";
import { RefField } from "./RefField";
import { TensorField } from "./TensorField";
import { TupleField } from "./TupleField";
import type { FieldProps, NoneChoice } from "./fieldProps";
import { useFieldLabel } from "./formContext";
import { perNameShape } from "./perNameShape";
import { isKeptLinksPath, isTimeStep, namesKindAt } from "./valuePaths";
import { tagOf } from "../shared/json";
import { isIterationDict, isNullType, isStringList } from "../shared/schemas";

/** The field for a value. */
export function ValueField({ schema, value, onChange, path, offerNone }: FieldProps & NoneChoice) {
  const label = useFieldLabel();
  const field = { value, onChange, path };
  const variants = schema.anyOf ?? [];

  // Check the path first. Only the path says that strings are joint or link names.
  const isKeptLinks = isKeptLinksPath(path);
  if (isKeptLinks) return <KeptLinksField value={value} onChange={onChange} />;
  const namesKind = namesKindAt(path);
  if (namesKind) {
    const types = variants.length ? variants : [schema];
    const names = { kind: namesKind, value, onChange, nullable: types.some(isNullType) };
    const takesList = types.some(isStringList);
    if (takesList) return <NamesField {...names} />;
    const takesOne = types.some(({ type }) => type === "string");
    if (takesOne) return <NameField {...names} />;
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
    return <RefField allowed={schema["x-ref"] ?? []} {...field} />;
  }
  if (tag === "$fn" || tag === "$code" || schema["x-fn"]) {
    return <FnField category={schema["x-fn"] ?? "any"} {...field} />;
  }
  if (tag === "$obj" || schema["x-obj"]) return <ObjField name={schema["x-obj"]} {...field} />;
  if (tag === "$tensor" || schema["x-tensor"]) return <TensorField value={value} onChange={onChange} />;

  if (schema.enum) return <EnumField options={schema.enum} value={value} onChange={onChange} />;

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
      const keysAreIterations = isIterationDict(schema);
      if (keysAreIterations) return <IterationsField item={item} {...field} />;
      return <MapField item={item} {...field} />;
    }
    default:
      return <AnyInput value={value} onChange={onChange} />;
  }
}
