import { useBuilder } from "../builder/BuilderContext";
import type { SensorData } from "../shared/api";

interface SensorListProps {
  /** The sensors to list, with their names */
  sensors: [string, SensorData][];
}

/** Links to the sensors on a link or a site. */
export function SensorList({ sensors }: SensorListProps) {
  const { select } = useBuilder();
  return sensors.map(([name, sensor]) => (
    <button key={name} className="linkish block" onClick={() => select({ kind: "sensor", name })}>
      {name} <span className="muted">{sensor.type}</span>
    </button>
  ));
}
