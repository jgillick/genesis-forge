import { useEffect, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import type { Scalars } from "../shared/api";
import { formatTick } from "./chartNumbers";

// Room for the values written beside the y axis
const Y_AXIS_WIDTH_PX = 60;
const HOVER_POINT_SIZE_PX = 6;

// The gaps allowed between steps on the x axis: 1, 2, 5, 10, 20, 50 and so on, up to 5 million
const STEP_INCREMENTS = [1, 10, 100, 1e3, 1e4, 1e5, 1e6].flatMap((power) => [power, 2 * power, 5 * power]);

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

/**
 * Draws a line of points in the element that gets the `container` ref, as wide as the element.
 * `hover` is the point nearest the cursor.
 */
export function useLinePlot(title: string, points: Scalars[string] | undefined, height: number) {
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

  return { container, hover };
}
