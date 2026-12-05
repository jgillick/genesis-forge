import { useEffect, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";

interface ChartProps {
  title: string;
  points: [number, number][] | undefined;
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

  const data: uPlot.AlignedData = [
    (points ?? []).map((p) => p[0]),
    (points ?? []).map((p) => p[1]),
  ];

  // Created once; later data goes through setData so the chart doesn't flicker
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
        cursor: { points: { size: 6 } },
        scales: { x: { time: false } },
        axes: [axis, { ...axis, size: 56 }],
        series: [
          {},
          { label: title, stroke: themeColor("--accent"), width: 2, points: { show: false } },
        ],
      },
      data,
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

  useEffect(() => {
    plot.current?.setData(data);
  }, [points]);

  const last = points?.length ? points[points.length - 1][1] : undefined;
  return (
    <figure className="chart">
      <figcaption>
        <span className="chart-title">{title}</span>
        <span className="chart-value">{last === undefined ? "—" : formatValue(last)}</span>
      </figcaption>
      <div ref={container} className="chart-plot" style={{ height }} />
      {!points?.length && <div className="chart-empty">No data yet</div>}
    </figure>
  );
}

function formatValue(value: number): string {
  const magnitude = Math.abs(value);
  if (magnitude !== 0 && (magnitude < 0.001 || magnitude >= 1e6)) return value.toExponential(2);
  return value.toLocaleString(undefined, { maximumFractionDigits: magnitude < 1 ? 4 : 2 });
}
