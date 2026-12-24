import { useBuilder } from "../builder/BuilderContext";
import type { Mount } from "../builder/selection";
import { QUICK_SENSORS } from "../robot/quickSensors";
import { aboutOf } from "../shared/words";

/** Buttons for the sensors most often added, and a list of the rest. */
export function SensorAdds({ mount }: { mount: Mount }) {
  const { registry, addSensor } = useBuilder();
  return (
    <div className="sensor-adds">
      {QUICK_SENSORS.map((type) => (
        <button key={type} className="button secondary" onClick={() => addSensor(mount, type)}>
          + {type}
        </button>
      ))}
      {registry?.sensors && (
        <select
          className="input add-sensor"
          value=""
          onChange={(event) => {
            const type = event.target.value;
            if (type) addSensor(mount, type);
          }}
          aria-label="Add another sensor"
        >
          <option value="">+ Another…</option>
          {Object.entries(registry.sensors)
            .filter(([type]) => !QUICK_SENSORS.includes(type))
            .map(([type, info]) => (
              <option key={type} value={type} title={aboutOf(info.doc)}>
                {type}
              </option>
            ))}
        </select>
      )}
    </div>
  );
}
