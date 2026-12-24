import { QUICK_SENSORS } from "./quickSensors";

interface AddSensorButtonsProps {
  /** The link or site the sensor goes on */
  name: string;
  /** What a screen reader calls the group of buttons */
  label: string;
  onAdd: (type: string) => void;
}

/** Buttons that add one of the common sensors to a link or site. */
export function AddSensorButtons({ name, label, onAdd }: AddSensorButtonsProps) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      <span className="segmented-label">Add to {name}:</span>
      {QUICK_SENSORS.map((type) => (
        <button key={type} onClick={() => onAdd(type)}>
          {type}
        </button>
      ))}
    </div>
  );
}
