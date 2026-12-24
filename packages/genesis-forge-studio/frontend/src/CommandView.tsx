// A command manager's ranges: what the commands it samples can be, each as a low and a high end
import { ReactNode } from "react";
import type { ManagerData, Schema } from "./api";
import { NumberInput } from "./inputs";
import { PageTitle } from "./PageTitle";
import { humanize, isPlainObject } from "./spec";

type Range = [number, number];

const isRange = (v: unknown): v is Range => Array.isArray(v) && v.length === 2 && v.every((n) => typeof n === "number");

/** What a range is measured in, by its key. */
function unitOf(key: string): string {
  if (/^ang_vel/.test(key)) return "rad/s";
  if (/vel/.test(key)) return "m/s";
  if (/^(heading|pitch|roll|yaw)$/.test(key)) return "rad";
  if (/^[xyz]$/.test(key)) return "m";
  return "";
}

interface CommandViewProps {
  title: string;
  manager: ManagerData;
  /** The schema of its range argument */
  schema: Schema;
  onChange: (range: unknown) => void;
  onShowSettings: () => void;
  switcher?: ReactNode;
}

export function CommandView({ title, manager, schema, onChange, onShowSettings, switcher }: CommandViewProps) {
  const value = manager.args.range;
  // A range is one pair, or pairs by name; the names it takes come from its schema
  const single = isRange(value) || (!isPlainObject(value) && !(schema.anyOf ?? [schema]).some((v) => v.properties));
  const keyed = (schema.anyOf ?? [schema]).find((v) => v.properties);
  const keys = single
    ? [""]
    : [...new Set([...Object.keys(keyed?.properties ?? {}), ...Object.keys(isPlainObject(value) ? value : {})])];
  const rangeOf = (key: string): Range | null => {
    const v = single ? value : isPlainObject(value) ? value[key] : undefined;
    return isRange(v) ? v : null;
  };
  const setRange = (key: string, next: Range) =>
    onChange(single ? next : { ...(isPlainObject(value) ? value : {}), [key]: next });
  // A new manager has none yet, so it can start from a range each
  const unset = keys.filter((k) => !rangeOf(k));
  const startRanges = () =>
    onChange(
      single
        ? [-1, 1]
        : { ...(isPlainObject(value) ? value : {}), ...Object.fromEntries(unset.map((k) => [k, [-1, 1]])) },
    );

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
      {unset.length > 0 && (
        <p className="command-unset">
          {unset.length === keys.length ? "No ranges yet." : `${unset.map((k) => humanize(k)).join(", ")} not set yet.`}{" "}
          <button className="button secondary small" onClick={startRanges}>
            Start {unset.length === keys.length ? "them" : unset.length === 1 ? "it" : "those"} at −1 to 1
          </button>
        </p>
      )}
      <div className="command-ranges">
        {keys.map((key) => (
          <RangeInputs
            key={key}
            label={key ? humanize(key) : "Range"}
            unit={unitOf(key)}
            range={rangeOf(key)}
            onChange={(r) => setRange(key, r)}
          />
        ))}
      </div>
    </div>
  );
}

/**
 * A range's two ends as numbers. Each end is kept as typed, not pushed past the other, as a
 * number on its way to another (the 0 of 0.25) would move the other end.
 */
function RangeInputs({
  label,
  unit,
  range,
  onChange,
}: {
  label: string;
  unit: string;
  range: Range | null;
  onChange: (r: Range) => void;
}) {
  const [low, high] = range ?? [null, null];
  return (
    <div className="range-inputs">
      <span className="range-label">
        {label} {unit && <span className="muted">{unit}</span>}
      </span>
      {/* An end not set yet mirrors the one typed, as most ranges go as far each way */}
      <NumberInput value={low} onChange={(v) => onChange([v, high ?? Math.abs(v)])} />
      <span className="muted">to</span>
      <NumberInput value={high} onChange={(v) => onChange([low ?? -Math.abs(v), v])} />
      {low !== null && high !== null && low > high && (
        <span className="range-backward">The low end is above the high end</span>
      )}
    </div>
  );
}
