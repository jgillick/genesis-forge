import { Picker } from "../forms/Picker";
import type { ObjectShape, SensorData } from "../shared/api";
import { fileName, objectsLabel } from "../shared/words";
import { useBuilder } from "./BuilderContext";
import { ManagerItems } from "./ManagerItems";
import { sensorChoices, shapeChoices } from "./outlineChoices";
import { OutlineItem } from "./OutlineItem";
import { WORLD } from "./purposes";
import { ScenePartItem } from "./ScenePartItem";
import { useHasProblemUnder } from "./useHasProblemUnder";

/** A sensor's type and where it is, like "IMU on base". */
function sensorDetail(sensor: SensorData): string {
  const place = sensor.site ? `site ${sensor.site}` : (sensor.link ?? "the base");
  return `${sensor.type} on ${place}`;
}

interface WorldItemsProps {
  /** Add a group of objects of this shape, like obstacles */
  onAddObjects: (shape: ObjectShape) => void;
  onAddManager: (className: string) => void;
}

/** The outline's items for the robot and what's around it. */
export function WorldItems({ onAddObjects, onAddManager }: WorldItemsProps) {
  const { spec, registry, preview, addSensor } = useBuilder();
  const hasProblemUnder = useHasProblemUnder();
  const { robot, terrain, camera } = spec.scene;
  const sensors = Object.entries(spec.scene.sensors ?? {});
  const objects = Object.entries(spec.scene.objects ?? {});
  // A sensor added here goes on the robot's base. You can move it afterwards.
  const baseLink = preview?.links[0]?.name ?? null;
  return (
    <>
      <ScenePartItem part="robot" label="Robot" detail={fileName(robot.file)} />
      {sensors.map(([name, sensor]) => (
        <OutlineItem
          key={name}
          target={{ kind: "sensor", name }}
          label={name}
          detail={sensorDetail(sensor)}
          hasProblems={hasProblemUnder(`scene.sensors.${name}`)}
        />
      ))}
      <Picker
        className="add-manager"
        choices={sensorChoices(registry)}
        placeholder="+ Add a sensor…"
        searchHint="Find a sensor, by name or by what it measures"
        onPick={(type) => addSensor({ link: baseLink }, type)}
        floating
      />
      <ScenePartItem part="terrain" label="Terrain" detail={terrain.type === "plane" ? "flat" : "grid"} />
      {objects.map(([name, group]) => (
        <OutlineItem
          key={name}
          target={{ kind: "object", name }}
          label={name}
          detail={objectsLabel(group)}
          hasProblems={hasProblemUnder(`scene.objects.${name}`)}
        />
      ))}
      <Picker
        className="add-manager"
        choices={shapeChoices(registry)}
        placeholder="+ Add objects…"
        searchHint="Find a shape"
        onPick={(shape) => onAddObjects(shape as ObjectShape)}
        floating
      />
      <ManagerItems purpose={WORLD} onAddManager={onAddManager} />
      <ScenePartItem part="camera" label="Camera" detail={camera === null ? "off" : undefined} />
      <ScenePartItem part="simulation" label="Simulation" />
    </>
  );
}
