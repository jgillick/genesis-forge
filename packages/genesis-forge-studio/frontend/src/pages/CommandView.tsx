// The page of a command manager: the ranges it picks its commands from, each a low and a high end
import type { ReactNode } from "react";
import type { ManagerData, Schema } from "../shared/api";
import { NumberInput } from "../forms/inputs";
import { PageTitle } from "../builder/PageTitle";
import { humanize, isPlainObject } from "../shared/spec";

type Range = [number, number];

// What the button for ranges that aren't set yet sets them to
const STARTING_RANGE: Range = [-1, 1];
const STARTING_RANGE_LABEL = "−1 to 1";

// Stands in for a range's name when the manager has one range without a name
const UNNAMED = "";

const isRange = (value: unknown): value is Range =>
  Array.isArray(value) && value.length === 2 && value.every((end) => typeof end === "number");

/** The unit a range is measured in, from the range's name. Empty if the name doesn't say. */
function unitOf(name: string): string {
  const isAngularVelocity = name.startsWith("ang_vel");
  if (isAngularVelocity) return "rad/s";
  const isVelocity = name.includes("vel");
  if (isVelocity) return "m/s";
  const isAngle = ["heading", "pitch", "roll", "yaw"].includes(name);
  if (isAngle) return "rad";
  const isPosition = ["x", "y", "z"].includes(name);
  return isPosition ? "m" : "";
}

interface CommandViewProps {
  title: string;
  manager: ManagerData;
  /** The schema of the manager's `range` argument */
  schema: Schema;
  onChange: (range: unknown) => void;
  onShowSettings: () => void;
  switcher?: ReactNode;
}

export function CommandView({ title, manager, schema, onChange, onShowSettings, switcher }: CommandViewProps) {
  // The argument is either one range, or a dict of ranges by name. The schema lists the names.
  const value = manager.args.range;
  const namedRanges = isPlainObject(value) ? value : {};
  const variants = schema.anyOf ?? [schema];
  const namedSchema = variants.find((variant) => variant.properties);
  const hasOneRange = isRange(value) || (!isPlainObject(value) && !namedSchema);

  const schemaNames = Object.keys(namedSchema?.properties ?? {});
  const allNames = new Set([...schemaNames, ...Object.keys(namedRanges)]);
  const names = hasOneRange ? [UNNAMED] : [...allNames];

  const rangeOf = (name: string): Range | null => {
    const range = hasOneRange ? value : namedRanges[name];
    return isRange(range) ? range : null;
  };
  const setRange = (name: string, range: Range) => onChange(hasOneRange ? range : { ...namedRanges, [name]: range });

  const unsetNames = names.filter((name) => !rangeOf(name));
  const nothingSet = unsetNames.length === names.length;
  const setStartingRanges = () => {
    if (hasOneRange) {
      onChange([...STARTING_RANGE]);
      return;
    }
    // Each name gets its own copy, so changing one range can't change another
    const added = Object.fromEntries(unsetNames.map((name) => [name, [...STARTING_RANGE]]));
    onChange({ ...namedRanges, ...added });
  };
  let unsetPronoun = "those";
  if (unsetNames.length === 1) unsetPronoun = "it";
  if (nothingSet) unsetPronoun = "them";

  return (
    <div className="item-page command-view">
      <header className="item-page-head">
        <PageTitle
          title={title}
          managerId={manager.id}
          managerClass={manager.class}
          selected={false}
          onSettings={onShowSettings}
          switcher={switcher}
        />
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

interface RangeInputsProps {
  label: string;
  unit: string;
  range: Range | null;
  onChange: (range: Range) => void;
}

/**
 * The low and high ends of a range. A low end above the high end gets a warning, and neither end
 * is moved to fix it. While you type 0.25, the field holds 0 first, and that would move the
 * other end.
 */
function RangeInputs({ label, unit, range, onChange }: RangeInputsProps) {
  const [low, high] = range ?? [null, null];
  // While one end isn't set, it mirrors the end you type, because most ranges are symmetric
  const setLow = (newLow: number) => onChange([newLow, high ?? Math.abs(newLow)]);
  const setHigh = (newHigh: number) => onChange([low ?? -Math.abs(newHigh), newHigh]);
  const isBackward = low !== null && high !== null && low > high;

  return (
    <div className="range-inputs">
      <span className="range-label">
        {label} {unit && <span className="muted">{unit}</span>}
      </span>
      <NumberInput value={low} onChange={setLow} label={`${label}, low end`} />
      <span className="muted">to</span>
      <NumberInput value={high} onChange={setHigh} label={`${label}, high end`} />
      {isBackward && <span className="range-backward">The low end is above the high end</span>}
    </div>
  );
}
