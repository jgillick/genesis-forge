import { useContext } from "react";
import { CrossIcon } from "../shared/CrossIcon";
import { NamePicker } from "./NamePicker";
import { NoisyNumber } from "./NoisyNumber";
import { NumberInput } from "./NumberInput";
import { RangeInput } from "./RangeInput";
import { RenameInput } from "./RenameInput";
import { FieldLabelContext, FormContext, partLabel, pointing, useFieldLabel } from "./formContext";
import { EVERY_NAME, matchTitle, matching } from "./namePatterns";
import { perNameLines } from "./perNameLines";
import type { Cell } from "./perNameShape";

/**
 * One value for every joint, or a value per joint name or pattern. A single value has no name.
 * Adding a second line turns the values into a dict.
 */
export function PerNameValues({
  cell,
  value,
  onChange,
}: {
  cell: Cell;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const { names, pointAt } = useContext(FormContext);
  const label = useFieldLabel();
  const joints = names?.joint ?? [];
  const { lines, add, rename, setLine, removeLine } = perNameLines(cell, value, onChange);

  return (
    <div className="per-name">
      {lines.map(([pattern, lineValue], index) => {
        const lineName = pattern ?? "every joint";
        return (
          <div
            key={pattern ?? "*"}
            className="per-name-row"
            {...pointing(pointAt, { kind: "joint", patterns: [pattern ?? EVERY_NAME] })}
          >
            {pattern === null ? (
              <span className="per-name-all">{lineName}</span>
            ) : (
              <span className="per-name-key" title={matchTitle(pattern, joints)}>
                <RenameInput
                  label="Joint name or pattern"
                  value={pattern}
                  onRename={(newPattern) => rename(pattern, newPattern)}
                />
                {joints.length > 0 && <span className="match-count">{matching(pattern, joints).length}</span>}
              </span>
            )}
            <FieldLabelContext.Provider value={partLabel(label, lineName)}>
              <CellInput cell={cell} value={lineValue} onChange={(newValue) => setLine(index, newValue)} />
            </FieldLabelContext.Provider>
            {lines.length > 1 && (
              <button
                className="icon-button"
                title="Remove this line"
                aria-label={`Remove ${lineName}`}
                onClick={() => removeLine(index)}
              >
                <CrossIcon />
              </button>
            )}
          </div>
        );
      })}
      <NamePicker
        kind="joint"
        names={joints}
        taken={lines.map(([pattern]) => pattern ?? EVERY_NAME)}
        onPick={add}
        title="Set it for a joint or group"
      />
    </div>
  );
}

function CellInput({ cell, value, onChange }: { cell: Cell; value: unknown; onChange: (value: unknown) => void }) {
  if (cell === "range") return <RangeInput value={value} onChange={onChange} />;
  if (cell === "number") return <NumberInput value={value} onChange={onChange} />;
  return <NoisyNumber value={value} onChange={onChange} />;
}
