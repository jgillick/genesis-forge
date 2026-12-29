import { useContext } from "react";
import { FormContext } from "../forms/formContext";
import { isPlainObject, tagOf } from "../shared/json";
import { aboutOf, moduleOf } from "../shared/words";
import { EventTiming } from "./EventTiming";
import type { ItemColumns } from "./itemRows";
import { itemFunction } from "./items";
import { itemSettingText } from "./itemText";

const WEIGHT_DIGITS = 4;

/** The class for a weight's color. A negative weight is a penalty. */
function weightClass(weight: number | null): string {
  if (weight === null) return "item-weight";
  return weight < 0 ? "item-weight penalty" : "item-weight reward";
}

interface ItemRowProps {
  name: string;
  value: unknown;
  columns: ItemColumns;
  /** For an observation: its size, or null if it's unknown. Undefined leaves out the column. */
  size?: number | null;
  hasProblems: boolean;
  isSelected: boolean;
  onSelect: () => void;
  onRemove: () => void;
}

/** One item in the table: its function, what that does, and the settings that have a column. */
export function ItemRow({ name, value, columns, size, hasProblems, isSelected, onSelect, onRemove }: ItemRowProps) {
  const { registry, code } = useContext(FormContext);
  const item = isPlainObject(value) ? value : {};
  const { fn, short, summary } = itemFunction(item);
  const module = moduleOf(fn);
  // Whether the function is from one of the user's own modules
  const isYours = Boolean(code?.modules.includes(module));
  const isCode = tagOf(item.fn) === "$code";
  const about = isCode ? "Python the builder can't edit" : aboutOf(registry?.functions[fn]?.doc);
  const weight = typeof item.weight === "number" ? item.weight : null;

  return (
    <tr className={isSelected ? "selected" : undefined} onClick={onSelect} aria-selected={isSelected}>
      <td className="item-name">
        <span className="item-key">
          {name}
          {hasProblems && (
            <span className="dot status-failed" role="img" aria-label="Has problems" title="Has problems" />
          )}
        </span>
        {short && short !== name && <span className="item-fn">{short}</span>}
        {isYours && (
          <span className="badge yours" title={`Your function, in ${module}.py`}>
            yours
          </span>
        )}
        {/* On a narrow screen, styles.css shows this in place of the What it does column */}
        {about && <span className="item-about-folded">{about}</span>}
      </td>
      <td className="item-about">
        {about || <span className="muted">{fn || "No function yet"}</span>}
        {summary && <span className="item-args">{summary}</span>}
      </td>
      {size !== undefined && (
        <td className="item-size">
          {size ?? (
            <span className="faint" title="Check the build to learn it">
              ?
            </span>
          )}
        </td>
      )}
      {columns.timing && (
        <td className="item-when">
          <EventTiming event={item} />
        </td>
      )}
      {columns.settings.map((setting) => {
        // The text for a function, like a curriculum's condition, is long, so it wraps
        const tag = tagOf(item[setting]);
        const holdsFunction = tag === "$fn" || tag === "$ref";
        return (
          <td key={setting} className={holdsFunction ? "item-setting long" : "item-setting"}>
            {setting in item ? itemSettingText(item[setting]) : <span className="faint">—</span>}
          </td>
        );
      })}
      {columns.weight && (
        <td className={weightClass(weight)}>{weight === null ? "—" : Number(weight.toPrecision(WEIGHT_DIGITS))}</td>
      )}
      <td className="item-remove">
        <button
          className="icon-button"
          title={`Remove ${name}`}
          aria-label={`Remove ${name}`}
          onClick={(event) => {
            // Stops the row from selecting the item that's being removed
            event.stopPropagation();
            onRemove();
          }}
        >
          ×
        </button>
      </td>
    </tr>
  );
}
