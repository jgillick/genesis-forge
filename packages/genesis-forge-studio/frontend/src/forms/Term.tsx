import { useContext } from "react";
import { CrossIcon } from "../shared/CrossIcon";
import { ItemEditor } from "./ItemEditor";
import { NumberInput } from "./NumberInput";
import { FormContext } from "./formContext";
import type { ItemProps } from "./itemProps";
import { itemFunction } from "../pages/items";
import { isPlainObject } from "../shared/json";

/**
 * One line for an item that holds a function, like a reward, with its name and weight. The line
 * opens to show the function and the item's settings.
 */
export function Term({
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
    <div className="term">
      <div className={`term-row${hasWeight ? "" : " unweighted"}`}>
        <button className="term-toggle" onClick={onToggle} aria-expanded={open}>
          <span className="caret" aria-hidden />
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
          <CrossIcon />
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
