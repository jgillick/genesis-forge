import { Row } from "../forms/Row";
import { ValueField } from "../forms/ValueField";
import type { SensorData } from "../shared/api";
import { vector } from "../shared/schemas";
import { NO_OFFSET } from "./mount";
import { useEditSensor } from "./useEditSensor";

interface SensorOffsetsProps {
  name: string;
  sensor: SensorData;
}

/** Where a sensor sits on its link. A sensor on a site has no offsets of its own. */
export function SensorOffsets({ name, sensor }: SensorOffsetsProps) {
  const editSensor = useEditSensor(name);
  return (
    <>
      <Row label="pos_offset" path={`scene.sensors.${name}.pos_offset`} hint="Metres, in the link's frame">
        <ValueField
          schema={vector(3)}
          value={sensor.pos_offset ?? NO_OFFSET}
          onChange={(offset) =>
            editSensor((draftSensor) => {
              draftSensor.pos_offset = offset as number[];
            })
          }
          path={`scene.sensors.${name}.pos_offset`}
        />
      </Row>
      <Row label="euler_offset" path={`scene.sensors.${name}.euler_offset`} hint="Degrees: roll, pitch, yaw">
        <ValueField
          schema={vector(3)}
          value={sensor.euler_offset ?? NO_OFFSET}
          onChange={(offset) =>
            editSensor((draftSensor) => {
              draftSensor.euler_offset = offset as number[];
            })
          }
          path={`scene.sensors.${name}.euler_offset`}
        />
      </Row>
    </>
  );
}
