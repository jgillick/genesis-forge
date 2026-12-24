import { useBuilder } from "../builder/BuilderContext";
import type { SensorData } from "../shared/api";

/** Returns a function that changes one sensor of the spec. */
export function useEditSensor(name: string) {
  const { edit } = useBuilder();
  return (change: (draftSensor: SensorData) => void) =>
    edit((draft) => {
      change(draft.scene.sensors![name]);
    });
}
