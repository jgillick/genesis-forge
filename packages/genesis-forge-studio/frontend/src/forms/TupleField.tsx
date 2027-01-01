import { NumberInput } from "./NumberInput";
import { ValueField } from "./ValueField";
import type { PartFieldProps } from "./fieldProps";
import { FieldLabelContext, partLabel, useFieldLabel } from "./formContext";
import { tupleAxes } from "./valuePaths";
import type { Schema } from "../shared/api";
import { isNumeric } from "../shared/schemas";

/** A list with a fixed number of values, like a position or a (min, max) range. */
export function TupleField({ items, value, onChange, path }: PartFieldProps & { items: Schema[] }) {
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
          <label
            key={index}
            className={axes[index].length > 1 ? "tuple-cell worded" : "tuple-cell"}
            title={axes[index]}
          >
            <span className="axis">{axes[index]}</span>
            {input}
          </label>
        );
      })}
    </div>
  );
}
