// The page of a command manager: the ranges it picks its commands from, each a low and a high end
import { useBuilder } from "../builder/BuilderContext";
import { commandRangeSchema } from "../builder/layout";
import type { OpenManager } from "../builder/layout";
import { PageTitle } from "../builder/PageTitle";
import { isPlainObject } from "../shared/json";
import { humanize } from "../shared/words";
import { RangeInputs } from "./RangeInputs";
import type { Range } from "./RangeInputs";
import { unitOf } from "./rangeUnits";

// What the button for ranges that aren't set yet sets them to
const STARTING_RANGE: Range = [-1, 1];
const STARTING_RANGE_LABEL = "−1 to 1";

// Stands in for a range's name when the manager has one range without a name
const UNNAMED = "";

const isRange = (value: unknown): value is Range =>
  Array.isArray(value) && value.length === 2 && value.every((end) => typeof end === "number");

interface CommandViewProps {
  open: OpenManager;
  onShowSettings: () => void;
}

export function CommandView({ open, onShowSettings }: CommandViewProps) {
  const { edit } = useBuilder();
  const { index, manager } = open;
  const setRanges = (ranges: unknown) =>
    edit((draft) => {
      draft.managers[index].args.range = ranges;
    });

  // The argument is either one range, or a dict of ranges by name. The schema lists the names.
  const value = manager.args.range;
  const namedRanges = isPlainObject(value) ? value : {};
  const schema = commandRangeSchema(open);
  const variants = schema?.anyOf ?? [schema];
  const namedSchema = variants.find((variant) => variant?.properties);
  const hasOneRange = isRange(value) || (!isPlainObject(value) && !namedSchema);

  const schemaNames = Object.keys(namedSchema?.properties ?? {});
  const allNames = new Set([...schemaNames, ...Object.keys(namedRanges)]);
  const names = hasOneRange ? [UNNAMED] : [...allNames];

  const rangeOf = (name: string): Range | null => {
    const range = hasOneRange ? value : namedRanges[name];
    return isRange(range) ? range : null;
  };
  const setRange = (name: string, range: Range) => setRanges(hasOneRange ? range : { ...namedRanges, [name]: range });

  const unsetNames = names.filter((name) => !rangeOf(name));
  const nothingSet = unsetNames.length === names.length;
  const setStartingRanges = () => {
    if (hasOneRange) {
      setRanges([...STARTING_RANGE]);
      return;
    }
    // Each name gets its own copy, so changing one range can't change another
    const added = Object.fromEntries(unsetNames.map((name) => [name, [...STARTING_RANGE]]));
    setRanges({ ...namedRanges, ...added });
  };
  let unsetPronoun = "those";
  if (unsetNames.length === 1) unsetPronoun = "it";
  if (nothingSet) unsetPronoun = "them";

  return (
    <div className="item-page command-view">
      <header className="item-page-head">
        <PageTitle manager={manager} selected={false} onSettings={onShowSettings} />
      </header>
      <p className="muted command-about">
        Each episode, and every so often within one, it picks a command at random from these ranges for the robot to
        follow. For a velocity in the plane, x is forward and y is to the left, as the robot sees it.
      </p>
      {unsetNames.length > 0 && (
        <p className="command-unset">
          {nothingSet ? "No ranges yet." : `${unsetNames.map(humanize).join(", ")} not set yet.`}{" "}
          <button className="button secondary small" onClick={setStartingRanges}>
            Start {unsetPronoun} at {STARTING_RANGE_LABEL}
          </button>
        </p>
      )}
      <div className="command-ranges">
        {names.map((name) => (
          <RangeInputs
            key={name}
            label={name === UNNAMED ? "Range" : humanize(name)}
            unit={unitOf(name)}
            range={rangeOf(name)}
            onChange={(range) => setRange(name, range)}
          />
        ))}
      </div>
    </div>
  );
}
