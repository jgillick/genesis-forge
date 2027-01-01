import { useContext, useState } from "react";
import { CrossIcon } from "../shared/CrossIcon";
import { RenameInput } from "./RenameInput";
import { ValueField } from "./ValueField";
import type { PartFieldProps } from "./fieldProps";
import { FieldLabelContext, FormContext } from "./formContext";
import { itemEdits } from "./itemEdits";
import type { Schema } from "../shared/api";
import { filterKeys, isPlainObject, tagOf } from "../shared/json";
import { defaultFor } from "../shared/schemas";

// How many iterations after the last one a new row starts at
const ITERATIONS_BETWEEN = 100;

/** Values to set at training iterations, like a reward's weight from iteration 200 on. */
export function IterationsField({ item, value, onChange, path }: PartFieldProps & { item: Schema }) {
  const { registry, targets } = useContext(FormContext);
  const values = isPlainObject(value) ? value : {};
  const { rename, setItem, remove } = itemEdits(values, onChange);
  const { rowKey, keepRowKey } = useRowKeys(values);

  // JavaScript keeps keys that are whole numbers in order, so the rows are always sorted
  const iterations = Object.keys(values);
  const lastIteration = iterations[iterations.length - 1];
  const add = () => {
    const isFirst = lastIteration === undefined;
    const iteration = isFirst ? 0 : Number(lastIteration) + ITERATIONS_BETWEEN;
    // A new row starts with the last value, which you usually only change a little
    const startValue = isFirst ? defaultFor(item, registry, targets) : structuredClone(values[lastIteration]);
    setItem(String(iteration), startValue);
  };
  const changeIteration = (from: string, to: string) => {
    const isWholeNumber = /^\d+$/.test(to);
    if (!isWholeNumber) return "An iteration is a whole number, 0 or more.";
    // "007" is the same iteration as "7"
    const iteration = String(Number(to));
    if (iteration === from) return null;
    const refusal = rename(from, iteration);
    if (refusal === null) keepRowKey(from, iteration);
    return refusal;
  };

  // Named values, like a velocity command's ranges, need the full width, so they go on their own line
  const hasNamedValues = Object.values(values).some((each) => isPlainObject(each) && tagOf(each) === null);
  const rowClass = hasNamedValues ? "map-row wide" : "map-row";

  return (
    <div className="map">
      {iterations.map((iteration) => (
        <div key={rowKey(iteration)} className={rowClass}>
          <span className="iteration">
            <span className="muted small">from</span>
            <RenameInput
              label={`Iteration ${iteration}`}
              value={iteration}
              onRename={(to) => changeIteration(iteration, to)}
            />
          </span>
          <div className="param-control">
            <FieldLabelContext.Provider value={`Value from iteration ${iteration}`}>
              <ValueField
                schema={item}
                value={values[iteration]}
                onChange={(newValue) => setItem(iteration, newValue)}
                path={`${path}.${iteration}`}
              />
            </FieldLabelContext.Provider>
          </div>
          <button
            className="icon-button"
            title={`Remove iteration ${iteration}`}
            aria-label={`Remove iteration ${iteration}`}
            onClick={() => remove(iteration)}
          >
            <CrossIcon />
          </button>
        </div>
      ))}
      <button className="add-button" onClick={add}>
        + Add an iteration
      </button>
    </div>
  );
}

/**
 * React keys for the rows. A row keeps its key when its iteration changes. With a new key, React
 * would replace the row, and lose the focus or the click that was on its way to the next field.
 */
function useRowKeys(values: Record<string, unknown>) {
  // The first iteration of each row that has changed since, by its iteration now
  const [firstIterations, setFirstIterations] = useState<Record<string, string>>({});
  const rowKey = (iteration: string) => {
    const first = firstIterations[iteration];
    // Another row can have that iteration by now, and it uses it as its key
    const isFree = first !== undefined && !(first in values);
    return isFree ? first : iteration;
  };
  const keepRowKey = (from: string, to: string) => {
    const key = rowKey(from);
    setFirstIterations((all) => ({ ...filterKeys(all, (iteration) => all[iteration] !== key), [to]: key }));
  };
  return { rowKey, keepRowKey };
}
