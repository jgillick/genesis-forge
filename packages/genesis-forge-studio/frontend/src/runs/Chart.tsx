import type { Scalars } from "../shared/api";
import { formatValue } from "./chartNumbers";
import { useLinePlot } from "./useLinePlot";

const DEFAULT_HEIGHT_PX = 200;

interface ChartProps {
  title: string;
  points: Scalars[string] | undefined;
  /** In pixels */
  height?: number;
}

/** A line chart of one scalar over training steps, sized to its container. */
export function Chart({ title, points, height = DEFAULT_HEIGHT_PX }: ChartProps) {
  const { container, hover } = useLinePlot(title, points, height);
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
