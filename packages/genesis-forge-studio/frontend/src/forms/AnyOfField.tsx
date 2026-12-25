import { useContext } from "react";
import { NumberInput } from "./NumberInput";
import { ValueField } from "./ValueField";
import { isOneLine, offeredVariants, variantIndexOf } from "./anyOf";
import type { FieldProps, NoneChoice } from "./fieldProps";
import { FormContext, partLabel, useFieldLabel } from "./formContext";
import { isTimeStep } from "./valuePaths";
import { defaultFor, isNullType, isNumeric, variantLabel } from "../shared/schemas";

/** A value that can be one of several types: a menu of the types, and the field for the current one. */
export function AnyOfField({ schema, value, onChange, path, offerNone = false }: FieldProps & NoneChoice) {
  const { registry, targets } = useContext(FormContext);
  const label = useFieldLabel();
  const variants = offeredVariants(schema, value, offerNone);
  if (variants.length === 1) {
    return <ValueField schema={variants[0]} value={value} onChange={onChange} path={path} />;
  }

  // "A number or None" is a number field that you can clear
  const listsNone = variants.some(isNullType);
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
