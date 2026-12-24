import { useBuilder } from "../builder/BuilderContext";
import { DocText } from "../forms/DocText";
import { ParamsForm } from "../forms/ParamsForm";
import { Row } from "../forms/Row";
import { ValueField } from "../forms/ValueField";
import type { SensorData } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { ANY_OBJECT_SCHEMA } from "./sceneParams";
import { useEditSensor } from "./useEditSensor";

interface SensorPatternProps {
  name: string;
  sensor: SensorData;
}

/** How a sensor's rays are laid out. Shows nothing for a sensor that doesn't cast rays. */
export function SensorPattern({ name, sensor }: SensorPatternProps) {
  const { registry } = useBuilder();
  const editSensor = useEditSensor(name);
  const info = registry?.sensors?.[sensor.type];
  const pattern = isPlainObject(sensor.options?.pattern) ? sensor.options.pattern : null;
  const { type: patternType, ...patternArgs } = pattern ?? {};
  const patternInfo = pattern ? registry?.patterns?.[String(patternType)] : undefined;
  const patternTypes = new Set(info?.patterns ?? []);
  if (pattern) patternTypes.add(String(patternType));
  const setPattern = (next: Record<string, unknown>) =>
    editSensor((draftSensor) => {
      draftSensor.options = { ...(draftSensor.options ?? {}), pattern: next };
    });
  if (patternTypes.size === 0) return null;

  return (
    <>
      <h4>Pattern</h4>
      <p className="doc">
        How its rays are laid out, in its own frame. The 3D view draws them, with a dot where each meets the ground.
      </p>
      <Row label="type">
        <select
          className="input"
          aria-label="Pattern type"
          value={String(patternType ?? "")}
          onChange={(event) => setPattern({ type: event.target.value })}
        >
          {!pattern && <option value="">Pick one…</option>}
          {[...patternTypes].map((type) => (
            <option key={type}>{type}</option>
          ))}
        </select>
      </Row>
      {pattern && patternInfo?.doc && <DocText text={patternInfo.doc} />}
      {pattern &&
        (patternInfo ? (
          <ParamsForm
            params={patternInfo.params}
            args={patternArgs}
            path={`scene.sensors.${name}.options.pattern`}
            onChange={(args) => setPattern({ type: patternType, ...args })}
          />
        ) : (
          <ValueField
            schema={ANY_OBJECT_SCHEMA}
            value={patternArgs}
            onChange={(args) => setPattern({ type: patternType, ...(args as object) })}
            path={`scene.sensors.${name}.options.pattern`}
          />
        ))}
    </>
  );
}
