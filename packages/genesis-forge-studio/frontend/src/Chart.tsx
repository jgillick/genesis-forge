import { useEffect, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import type { Scalars } from "./api";

interface ChartProps {
  title: string;
  points: Scalars[string] | undefined;
  height?: number;
}

/** The chart colors come from the page's CSS variables, so they follow light and dark mode. */
function themeColor(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** A line chart of one scalar over training steps, sized to its container. */
export function Chart({ title, points, height = 200 }: ChartProps) {
  const container = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  // The point under the pointer, and where it is in the plot, for the tooltip
  const [hover, setHover] = useState<{ x: number; y: number; step: number; value: number } | null>(null);

  // Created once and empty. The points go through setData below, so new ones don't make it flicker.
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
        // Hovering shows a point's value; dragging doesn't zoom, so a chart always shows the whole run
        cursor: { points: { size: 6 }, drag: { x: false, y: false, setScale: false } },
        scales: { x: { time: false } },
        axes: [
          // Steps are whole numbers, so a short run doesn't get ticks at 3.1, 3.2…
          { ...axis, incrs: STEP_INCREMENTS, values: (_u, splits) => splits.map((v) => v.toLocaleString()) },
          { ...axis, size: 60, values: (_u, splits, _axis, _space, incr) => splits.map((v) => formatTick(v, incr)) },
        ],
        series: [
          {},
          { label: title, stroke: themeColor("--accent"), width: 2, points: { show: false } },
        ],
        hooks: {
          // The cursor snaps to the nearest step; the plotting area sits inside the axes, so its
          // offset is added to put the tooltip on the point
          setCursor: [
            (u) => {
              const i = u.cursor.idx;
              const value = i == null ? null : u.data[1][i];
              if (i == null || value == null) return setHover(null);
              const step = u.data[0][i];
              const over = u.over.getBoundingClientRect();
              const frame = element.getBoundingClientRect();
              setHover({
                x: over.left - frame.left + u.valToPos(step, "x"),
                y: over.top - frame.top + u.valToPos(value, "y"),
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

  // This follows the title and height too, since changing them makes a new, empty plot
  useEffect(() => {
    const steps = (points ?? []).map(([step]) => step);
    const values = (points ?? []).map(([, value]) => value);
    plot.current?.setData([steps, values]);
  }, [points, title, height]);

  const last = points?.[points.length - 1]?.[1];
  // Null is a value that was NaN or infinite, where the line has a gap
  let latestValue = "—";
  if (last === null) latestValue = "not finite";
  else if (last !== undefined) latestValue = formatValue(last);
  return (
    <figure className="chart">
      <figcaption>
        <span className="chart-title">{title}</span>
        <span className="chart-value">{latestValue}</span>
      </figcaption>
      <div className="chart-plot-frame">
        <div ref={container} className="chart-plot" style={{ height }} />
        {hover && (
          // Opens toward the middle, so a point near either edge keeps its tooltip in the chart
          <div
            className={`chart-tooltip${hover.x > (container.current?.clientWidth ?? 0) / 2 ? " left" : ""}`}
            style={{ left: hover.x, top: hover.y }}
          >
            <span className="chart-tooltip-value">{formatValue(hover.value)}</span>
            <span className="chart-tooltip-step">step {hover.step.toLocaleString()}</span>
          </div>
        )}
      </div>
      {!points?.length && <div className="chart-empty">No data yet</div>}
    </figure>
  );
}

const STEP_INCREMENTS = [1, 2, 5].flatMap((m) => [1, 10, 100, 1e3, 1e4, 1e5, 1e6].map((p) => m * p)).sort((a, b) => a - b);

/**
 * A tick, with just enough digits to tell it from the next one: a learning rate of 1e-5
 * moving by 1e-7 reads 1.00e-5, 1.01e-5, rather than 0, 0, 0.
 */
function formatTick(value: number, step: number): string {
  if (value === 0) return "0";
  const magnitude = Math.abs(value);
  const stepDigits = Math.max(0, -Math.floor(Math.log10(step)));
  if (magnitude < 1e-3 || magnitude >= 1e6) {
    const digits = Math.max(0, Math.floor(Math.log10(magnitude)) - Math.floor(Math.log10(step)));
    return value.toExponential(Math.min(digits, 6));
  }
  return value.toFixed(Math.min(stepDigits, 8));
}

function formatValue(value: number): string {
  const magnitude = Math.abs(value);
  if (magnitude !== 0 && (magnitude < 0.001 || magnitude >= 1e6)) return value.toExponential(2);
  return value.toLocaleString(undefined, { maximumFractionDigits: magnitude < 1 ? 4 : 2 });
}
