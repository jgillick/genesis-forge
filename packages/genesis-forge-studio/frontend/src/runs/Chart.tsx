import { useEffect, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import type { Scalars } from "../shared/api";

const DEFAULT_HEIGHT_PX = 200;
// Room for the values written beside the y axis
const Y_AXIS_WIDTH_PX = 60;
const HOVER_POINT_SIZE_PX = 6;

// Values closer to 0 than the first, or as large as the second, are written like 1.5e-5
const SCIENTIFIC_BELOW = 1e-3;
const SCIENTIFIC_FROM = 1e6;
const MAX_TICK_DECIMALS = 8;
const MAX_TICK_EXPONENT_DECIMALS = 6;

// The gaps allowed between steps on the x axis: 1, 2, 5, 10, 20, 50 and so on, up to 5 million
const STEP_INCREMENTS = [1, 10, 100, 1e3, 1e4, 1e5, 1e6].flatMap((power) => [power, 2 * power, 5 * power]);

interface ChartProps {
  title: string;
  points: Scalars[string] | undefined;
  /** In pixels */
  height?: number;
}

interface HoveredPoint {
  /** Where the point is in the chart, in pixels */
  x: number;
  y: number;
  step: number;
  value: number;
}

/** A color from the page's CSS variables, like "--accent", as light or dark mode sets it. */
function themeColor(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** A line chart of one scalar over training steps, sized to its container. */
export function Chart({ title, points, height = DEFAULT_HEIGHT_PX }: ChartProps) {
  const container = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  // The point the tooltip shows
  const [hover, setHover] = useState<HoveredPoint | null>(null);

  // Create the plot once, with no points. The effect below adds the points with setData, so the
  // chart doesn't flicker when new ones arrive.
  useEffect(() => {
    const element = container.current;
    if (!element) return;
    const axis = {
      stroke: themeColor("--text-muted"),
      grid: { stroke: themeColor("--grid"), width: 1 },
      ticks: { stroke: themeColor("--grid"), width: 1 },
      // The axes are drawn on a canvas, which can't read CSS variables
      font: "11px ui-monospace, SFMono-Regular, Menlo, monospace",
    };
    plot.current = new uPlot(
      {
        width: element.clientWidth,
        height,
        legend: { show: false },
        // Dragging doesn't zoom, so a chart always shows the whole run
        cursor: { points: { size: HOVER_POINT_SIZE_PX }, drag: { x: false, y: false, setScale: false } },
        scales: { x: { time: false } },
        axes: [
          // Steps are whole numbers, so STEP_INCREMENTS keeps ticks off 3.1 or 3.2 in a short run
          {
            ...axis,
            incrs: STEP_INCREMENTS,
            values: (_plot, ticks) => ticks.map((step) => step.toLocaleString()),
          },
          {
            ...axis,
            size: Y_AXIS_WIDTH_PX,
            values: (_plot, ticks, _axis, _space, increment) => ticks.map((value) => formatTick(value, increment)),
          },
        ],
        series: [{}, { label: title, stroke: themeColor("--accent"), width: 2, points: { show: false } }],
        hooks: {
          setCursor: [
            (chart) => {
              // The point nearest the cursor
              const index = chart.cursor.idx;
              const [steps, values] = chart.data;
              const value = index == null ? null : values[index];
              if (index == null || value == null) {
                setHover(null);
                return;
              }
              const step = steps[index];
              // valToPos measures from the plotting area, which is inside the axes. Add the
              // area's own offset to get a position in the whole chart.
              const plotArea = chart.over.getBoundingClientRect();
              const frame = element.getBoundingClientRect();
              setHover({
                x: plotArea.left - frame.left + chart.valToPos(step, "x"),
                y: plotArea.top - frame.top + chart.valToPos(value, "y"),
                step,
                value,
              });
            },
          ],
        },
      },
      [[], []],
      element,
    );
    const resize = new ResizeObserver(() => {
      plot.current?.setSize({ width: element.clientWidth, height });
    });
    resize.observe(element);
    return () => {
      resize.disconnect();
      plot.current?.destroy();
      plot.current = null;
    };
  }, [title, height]);

  // Changing the title or height makes a new, empty plot, so add the points again then too
  useEffect(() => {
    const steps = (points ?? []).map(([step]) => step);
    const values = (points ?? []).map(([, value]) => value);
    plot.current?.setData([steps, values]);
  }, [points, title, height]);

  const last = points?.[points.length - 1]?.[1];
  // A value is null where it was NaN or infinite. The line has a gap there.
  let latestValue = "—";
  if (last === null) latestValue = "not finite";
  else if (last !== undefined) latestValue = formatValue(last);
  const chartWidth = container.current?.clientWidth ?? 0;
  // The tooltip opens toward the middle, so it stays inside the chart
  const opensLeft = hover !== null && hover.x > chartWidth / 2;

  return (
    <figure className="chart">
      <figcaption>
        <span className="chart-title">{title}</span>
        <span className="chart-value">{latestValue}</span>
      </figcaption>
      <div className="chart-plot-frame">
        <div ref={container} className="chart-plot" style={{ height }} />
        {hover && (
          <div className={`chart-tooltip${opensLeft ? " left" : ""}`} style={{ left: hover.x, top: hover.y }}>
            <span className="chart-tooltip-value">{formatValue(hover.value)}</span>
            <span className="chart-tooltip-step">step {hover.step.toLocaleString()}</span>
          </div>
        )}
      </div>
      {!points?.length && <div className="chart-empty">No data yet</div>}
    </figure>
  );
}

const needsScientific = (magnitude: number) => magnitude < SCIENTIFIC_BELOW || magnitude >= SCIENTIFIC_FROM;

/** The power of ten a positive number is written with, like -5 for 2e-5. */
const exponentOf = (value: number) => Math.floor(Math.log10(value));

/**
 * A tick on the y axis, with just enough digits to tell it from the next one. For a learning rate
 * of 1e-5 with ticks 1e-7 apart, that's 1.00e-5 and 1.01e-5, rather than 0 and 0.
 */
function formatTick(value: number, increment: number): string {
  if (value === 0) return "0";
  const magnitude = Math.abs(value);
  const incrementExponent = exponentOf(increment);
  const isScientific = needsScientific(magnitude);
  if (isScientific) {
    const digits = Math.max(0, exponentOf(magnitude) - incrementExponent);
    return value.toExponential(Math.min(digits, MAX_TICK_EXPONENT_DECIMALS));
  }
  const decimals = Math.max(0, -incrementExponent);
  return value.toFixed(Math.min(decimals, MAX_TICK_DECIMALS));
}

function formatValue(value: number): string {
  const magnitude = Math.abs(value);
  const isScientific = magnitude !== 0 && needsScientific(magnitude);
  if (isScientific) return value.toExponential(2);
  return value.toLocaleString(undefined, { maximumFractionDigits: magnitude < 1 ? 4 : 2 });
}
