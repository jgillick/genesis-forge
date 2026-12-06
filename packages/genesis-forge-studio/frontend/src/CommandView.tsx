// A command manager's ranges, drawn: what the commands it samples can be, as a box for a
// position or velocity in the plane, and a bar for each other range, with ends to drag
import { PointerEvent as ReactPointerEvent, ReactNode, useRef, useState } from "react";
import type { ManagerData, Schema } from "./api";
import { NumberInput } from "./inputs";
import { PageTitle } from "./PageTitle";
import { humanize, isPlainObject } from "./spec";

type Range = [number, number];
// Dragging snaps to this
const STEP = 0.05;
// The two ranges drawn together as a box, by their keys: forward on x, sideways on y
const PLANES: [string, string][] = [
  ["lin_vel_x", "lin_vel_y"],
  ["x", "y"],
];

const isRange = (v: unknown): v is Range => Array.isArray(v) && v.length === 2 && v.every((n) => typeof n === "number");
const snap = (v: number) => Number((Math.round(v / STEP) * STEP).toFixed(4));

/** What a range is measured in, by its key. */
function unitOf(key: string): string {
  if (/^ang_vel/.test(key)) return "rad/s";
  if (/vel/.test(key)) return "m/s";
  if (/^(heading|pitch|roll|yaw)$/.test(key)) return "rad";
  if (/^[xyz]$/.test(key)) return "m";
  return "";
}

/** How far the axes go: past the furthest end, to a round number, so there's room to drag out. */
function extentOf(ranges: Range[]): number {
  const far = Math.max(1, ...ranges.flat().map(Math.abs));
  return Math.ceil(far * 1.25 * 2) / 2;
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
  const keys = single ? [""] : [...new Set([...Object.keys(keyed?.properties ?? {}), ...Object.keys(isPlainObject(value) ? value : {})])];
  const rangeOf = (key: string): Range | null => {
    const v = single ? value : isPlainObject(value) ? value[key] : undefined;
    return isRange(v) ? v : null;
  };
  const setRange = (key: string, next: Range) =>
    onChange(single ? next : { ...(isPlainObject(value) ? value : {}), [key]: next });
  const plane = PLANES.find(([a, b]) => keys.includes(a) && keys.includes(b));
  // A new manager has none yet, and nothing drawn to drag, so it can start from a range each
  const unset = keys.filter((k) => !rangeOf(k));
  const startRanges = () =>
    onChange(single ? [-1, 1] : { ...(isPlainObject(value) ? value : {}), ...Object.fromEntries(unset.map((k) => [k, [-1, 1]])) });
  const bars = keys.filter((k) => !plane?.includes(k));
  // Fixed while dragging, so the axes don't move under the pointer
  const [frozen, setFrozen] = useState<number | null>(null);
  const extent = frozen ?? extentOf(keys.map(rangeOf).filter((r): r is Range => r !== null));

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
        Each episode, and every so often within one, it picks a command at random from these ranges for the robot to follow. Drag
        an edge to change one.
      </p>
      {unset.length > 0 && (
        <p className="command-unset">
          {unset.length === keys.length ? "No ranges yet." : `${unset.map((k) => humanize(k)).join(", ")} not set yet.`}{" "}
          <button className="button secondary small" onClick={startRanges}>
            Start {unset.length === keys.length ? "them" : unset.length === 1 ? "it" : "those"} at −1 to 1
          </button>
        </p>
      )}
      {plane && (
        <PlaneBox
          keys={plane}
          ranges={[rangeOf(plane[0]), rangeOf(plane[1])]}
          extent={extent}
          onFreeze={setFrozen}
          onChange={(i, r) => setRange(plane[i], r)}
        />
      )}
      <div className="command-bars">
        {bars.map((key) => (
          <RangeBar
            key={key}
            label={key ? humanize(key) : "Range"}
            unit={unitOf(key)}
            range={rangeOf(key)}
            extent={extent}
            onFreeze={setFrozen}
            onChange={(r) => setRange(key, r)}
          />
        ))}
      </div>
    </div>
  );
}

/** Dragging a value along an axis, from the element it's measured across. */
function useDrag(onFreeze: (extent: number | null) => void, extent: number) {
  const box = useRef<DOMRect | null>(null);
  return (e: ReactPointerEvent<Element>, frame: Element, move: (fraction: { x: number; y: number }) => void) => {
    e.preventDefault();
    e.stopPropagation();
    box.current = frame.getBoundingClientRect();
    onFreeze(extent);
    const onMove = (ev: PointerEvent) => {
      const r = box.current!;
      move({ x: (ev.clientX - r.left) / r.width, y: (ev.clientY - r.top) / r.height });
    };
    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      onFreeze(null);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  };
}

/** Two ranges as a box in the plane, with forward up the page and left to the left. */
function PlaneBox({
  keys,
  ranges,
  extent,
  onFreeze,
  onChange,
}: {
  keys: [string, string];
  ranges: [Range | null, Range | null];
  extent: number;
  onFreeze: (extent: number | null) => void;
  onChange: (index: 0 | 1, range: Range) => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const drag = useDrag(onFreeze, extent);
  const SIZE = 320;
  // Forward (x) is up the page, and positive y is to the left, as the robot sees it
  const toPx = (v: number) => ((v + extent) / (2 * extent)) * SIZE;
  const fromFraction = (f: number) => snap(f * 2 * extent - extent);
  const [fx, fy] = ranges;
  const x = fx ?? [0, 0];
  const y = fy ?? [0, 0];
  const top = SIZE - toPx(x[1]);
  const bottom = SIZE - toPx(x[0]);
  const left = SIZE - toPx(y[1]);
  const right = SIZE - toPx(y[0]);
  // Each edge moves one end of one range, never past the other end
  const edge = (index: 0 | 1, end: 0 | 1) => (e: ReactPointerEvent<SVGRectElement>) =>
    drag(e, svg.current!, ({ x: fx2, y: fy2 }) => {
      const current = index === 0 ? x : y;
      const v = fromFraction(1 - (index === 0 ? fy2 : fx2));
      const next: Range = end === 0 ? [Math.min(v, current[1]), current[1]] : [current[0], Math.max(v, current[0])];
      onChange(index, next);
    });
  const ticks = [-extent, -extent / 2, 0, extent / 2, extent];
  const unit = unitOf(keys[0]);

  return (
    <div className="plane-box">
      <svg ref={svg} viewBox={`-42 -14 ${SIZE + 56} ${SIZE + 44}`} width={SIZE + 56} height={SIZE + 44} role="img" aria-label="The ranges as a box">
        <rect className="plane-bg" x={0} y={0} width={SIZE} height={SIZE} />
        {ticks.map((t) => (
          <g key={t}>
            <line className={t === 0 ? "plane-axis" : "plane-grid"} x1={toPx(t)} x2={toPx(t)} y1={0} y2={SIZE} />
            <line className={t === 0 ? "plane-axis" : "plane-grid"} y1={toPx(t)} y2={toPx(t)} x1={0} x2={SIZE} />
            <text className="plane-tick" x={-6} y={SIZE - toPx(t) + 3} textAnchor="end">
              {t}
            </text>
            <text className="plane-tick" x={SIZE - toPx(t)} y={SIZE + 14} textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
        <rect className="plane-range" x={left} y={top} width={Math.max(right - left, 1)} height={Math.max(bottom - top, 1)} />
        {/* The edges, wide enough to grab */}
        <rect className="plane-edge horizontal" x={left} y={top - 5} width={right - left} height={10} onPointerDown={edge(0, 1)} />
        <rect className="plane-edge horizontal" x={left} y={bottom - 5} width={right - left} height={10} onPointerDown={edge(0, 0)} />
        <rect className="plane-edge vertical" x={left - 5} y={top} width={10} height={bottom - top} onPointerDown={edge(1, 1)} />
        <rect className="plane-edge vertical" x={right - 5} y={top} width={10} height={bottom - top} onPointerDown={edge(1, 0)} />
      </svg>
      <div className="plane-values">
        <p className="muted small plane-caption">
          As the robot sees it: forward is up, and left is to the left{unit && `, in ${unit}`}.
        </p>
        {keys.map((key, i) => (
          <RangeInputs key={key} label={humanize(key)} unit={unitOf(key)} range={ranges[i]} onChange={(r) => onChange(i as 0 | 1, r)} />
        ))}
      </div>
    </div>
  );
}

/** One range as a bar along an axis, with ends to drag. */
function RangeBar({
  label,
  unit,
  range,
  extent,
  onFreeze,
  onChange,
}: {
  label: string;
  unit: string;
  range: Range | null;
  extent: number;
  onFreeze: (extent: number | null) => void;
  onChange: (range: Range) => void;
}) {
  const track = useRef<HTMLDivElement>(null);
  const drag = useDrag(onFreeze, extent);
  const r = range ?? [0, 0];
  const at = (v: number) => `${((v + extent) / (2 * extent)) * 100}%`;
  const end = (which: 0 | 1) => (e: ReactPointerEvent<HTMLSpanElement>) =>
    drag(e, track.current!, ({ x }) => {
      const v = snap(x * 2 * extent - extent);
      onChange(which === 0 ? [Math.min(v, r[1]), r[1]] : [r[0], Math.max(v, r[0])]);
    });
  return (
    <div className="range-bar">
      <RangeInputs label={label} unit={unit} range={range} onChange={onChange} />
      <div className="range-track" ref={track}>
        <span className="range-zero" style={{ left: at(0) }} />
        <span className="range-fill" style={{ left: at(r[0]), width: `calc(${at(r[1])} - ${at(r[0])})` }} />
        <span className="range-end" style={{ left: at(r[0]) }} onPointerDown={end(0)} title="Drag the low end" />
        <span className="range-end" style={{ left: at(r[1]) }} onPointerDown={end(1)} title="Drag the high end" />
        <span className="range-scale" style={{ left: 0 }}>
          {-extent}
        </span>
        <span className="range-scale" style={{ right: 0 }}>
          {extent}
        </span>
      </div>
    </div>
  );
}

/** A range's two ends as numbers, for typing exact values. */
function RangeInputs({ label, unit, range, onChange }: { label: string; unit: string; range: Range | null; onChange: (r: Range) => void }) {
  const [low, high] = range ?? [null, null];
  return (
    <div className="range-inputs">
      <span className="range-label">
        {label} {unit && <span className="muted">{unit}</span>}
      </span>
      <NumberInput value={low} onChange={(v) => onChange([v, Math.max(v, high ?? v)])} />
      <span className="muted">to</span>
      <NumberInput value={high} onChange={(v) => onChange([Math.min(low ?? v, v), v])} />
    </div>
  );
}
