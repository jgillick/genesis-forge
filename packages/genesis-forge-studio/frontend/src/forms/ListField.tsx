import { useContext } from "react";
import { CrossIcon } from "../shared/CrossIcon";
import { ValueField } from "./ValueField";
import type { PartFieldProps } from "./fieldProps";
import { FieldLabelContext, FormContext, partLabel, useFieldLabel } from "./formContext";
import type { Schema } from "../shared/api";
import { defaultFor } from "../shared/schemas";

/** A list of any length, with buttons to add and remove values. */
export function ListField({ item, value, onChange, path }: PartFieldProps & { item: Schema }) {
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
              <CrossIcon />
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
