import { FnField } from "./FnField";
import { NumberInput } from "./NumberInput";
import { ParamsForm } from "./ParamsForm";
import { Problems } from "./Problems";
import { RenameInput } from "./RenameInput";
import { Row } from "./Row";
import type { ItemProps } from "./itemProps";
import { splitItem } from "./itemSettings";
import { itemNoun } from "../pages/items";
import { isPlainObject } from "../shared/json";
import { capitalize } from "../shared/words";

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

  const { separateKeys, separateArgs, settingArgs, settingParams } = splitItem(item, term);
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
        <Row label="weight" path={`${path}.weight`} hint="Positive to reward it, negative to penalise it">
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
      {Object.keys(settingParams).length > 0 && (
        <>
          {fnSchema && <h4 className="term-subhead">{settingsTitle}</h4>}
          <ParamsForm
            params={settingParams}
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
