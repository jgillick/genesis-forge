import { useBuilder } from "../builder/BuilderContext";
import { DocText } from "../forms/DocText";
import { ParamsForm } from "../forms/ParamsForm";
import { Problems } from "../forms/Problems";
import { RenameInput } from "../forms/RenameInput";
import { Row } from "../forms/Row";
import { ValueField } from "../forms/ValueField";
import { isPlainObject, renameKey } from "../shared/json";
import { nameProblem } from "../shared/names";
import { countManagerRefs, renameRefs } from "../shared/refs";
import { MountPicker } from "./MountPicker";
import { ANY_OBJECT_SCHEMA } from "./sceneParams";
import { SensorOffsets } from "./SensorOffsets";
import { SensorPattern } from "./SensorPattern";
import { useEditSensor } from "./useEditSensor";

/** A sensor's type, mount, ray pattern and options. */
export function SensorInspector({ name }: { name: string }) {
  const { spec, registry, edit, select } = useBuilder();
  const editSensor = useEditSensor(name);
  const sensor = spec.scene.sensors?.[name];
  if (!sensor) return <p className="muted inspector-empty">There's no sensor '{name}' any more.</p>;
  const path = `scene.sensors.${name}`;
  const info = registry?.sensors?.[sensor.type];
  const sensorTypes = new Set([...Object.keys(registry?.sensors ?? {}), sensor.type]);
  const references = countManagerRefs(spec.managers, `sensors.${name}`);

  // The pattern is an option too, but has a form of its own
  const { pattern: patternOption, ...otherOptions } = sensor.options ?? {};
  const pattern = isPlainObject(patternOption) ? patternOption : null;
  const setOptions = (next: Record<string, unknown>) =>
    editSensor((draftSensor) => {
      draftSensor.options = pattern ? { ...next, pattern } : next;
    });

  const rename = (to: string) => {
    const problem = nameProblem(to, Object.keys(spec.scene.sensors ?? {}));
    if (problem) return problem;
    edit((draft) => {
      draft.scene.sensors = renameKey(draft.scene.sensors ?? {}, name, to);
      draft.managers = renameRefs(draft.managers, `sensors.${name}`, `sensors.${to}`);
    });
    select({ kind: "sensor", name: to });
    return null;
  };
  const remove = () => {
    const agreed =
      references === 0 ||
      confirm(`${references} argument${references > 1 ? "s" : ""} point to this sensor. Remove it anyway?`);
    if (!agreed) return;
    edit((draft) => {
      delete draft.scene.sensors![name];
    });
    select(null);
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">sensor</span>
        <h2>{name}</h2>
        {info?.doc && <DocText text={info.doc} />}
        <p className="doc">
          {sensor.site
            ? "It sits where its site is in the robot's model."
            : "Drag it in the 3D view, or set its offset from the link here. Angles are in degrees."}
        </p>
      </header>
      <Problems path={path} />
      <Row label="name" hint={`Managers refer to it as sensors.${name}`}>
        <RenameInput value={name} onRename={rename} />
      </Row>
      <Row label="type">
        <select
          className="input"
          aria-label="Sensor type"
          value={sensor.type}
          onChange={(event) =>
            editSensor((draftSensor) => {
              draftSensor.type = event.target.value;
            })
          }
        >
          {[...sensorTypes].map((type) => (
            <option key={type}>{type}</option>
          ))}
        </select>
        {registry && !info && (
          <p className="bad small">Genesis has no sensor '{sensor.type}' that attaches to a link.</p>
        )}
      </Row>
      <MountPicker name={name} sensor={sensor} />
      {!sensor.site && <SensorOffsets name={name} sensor={sensor} />}
      <SensorPattern name={name} sensor={sensor} />
      <h4>Options</h4>
      {info ? (
        <ParamsForm params={info.params} args={otherOptions} path={`${path}.options`} onChange={setOptions} />
      ) : (
        <ValueField
          schema={ANY_OBJECT_SCHEMA}
          value={otherOptions}
          onChange={(options) => setOptions(options as Record<string, unknown>)}
          path={`${path}.options`}
        />
      )}
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove {name}
        </button>
      </div>
    </div>
  );
}
