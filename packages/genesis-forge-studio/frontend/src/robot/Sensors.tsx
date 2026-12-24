import { TransformControls } from "@react-three/drei";
import { useMemo, useState } from "react";
import * as THREE from "three";
import type { Selection } from "../builder/selection";
import type { RobotPreview, SensorData } from "../shared/api";
import { GizmoMode, keepArrowsOnTheirAxes } from "./gizmo";
import { SensorMarker } from "./SensorMarker";
import { linkMatrix, sensorMatrix, siteMatrix, toOffsets } from "./transforms";

interface SensorsProps {
  preview: RobotPreview;
  sensors: Record<string, SensorData>;
  selectedSensor: string | null;
  /** Whether the selected sensor can be dragged */
  canDrag: boolean;
  mode: GizmoMode;
  onSelect: (selection: Selection) => void;
  /** A sensor was dragged to a new offset from its link: metres, and xyz degrees */
  onMoveSensor: (name: string, pos: number[], euler: number[]) => void;
}

/** A marker for each sensor, and the gizmo that drags the selected one. */
export function Sensors({ preview, sensors, selectedSensor, canDrag, mode, onSelect, onMoveSensor }: SensorsProps) {
  const links = useMemo(() => new Map(preview.links.map((link) => [link.name, link])), [preview]);
  const sites = useMemo(() => new Map(preview.sites.map((site) => [site.name, site])), [preview]);
  const [selectedObject, setSelectedObject] = useState<THREE.Object3D | null>(null);

  // Genesis puts a sensor without a link on the first link
  const linkFor = (sensor: SensorData | undefined) => links.get(sensor?.link ?? "") ?? preview.links[0];

  /** Where a sensor is: on its site, or at its offset from its link. Null if the robot doesn't have the site. */
  const matrixOf = (sensor: SensorData) => {
    if (!sensor.site) return sensorMatrix(linkFor(sensor), sensor);
    const site = sites.get(sensor.site);
    return site ? siteMatrix(links, site) : null;
  };

  const finishMove = () => {
    if (!selectedObject || !selectedSensor) return;
    const link = linkFor(sensors[selectedSensor]);
    // The spec keeps a sensor's pose relative to its link
    const offset = linkMatrix(link).invert().multiply(selectedObject.matrixWorld);
    const position = new THREE.Vector3();
    const quaternion = new THREE.Quaternion();
    offset.decompose(position, quaternion, new THREE.Vector3());
    const { pos_offset, euler_offset } = toOffsets(position.toArray(), quaternion);
    onMoveSensor(selectedSensor, pos_offset, euler_offset);
  };

  return (
    <>
      {Object.entries(sensors).map(([name, sensor]) => {
        const matrix = matrixOf(sensor);
        if (!matrix) return null;
        const isSelected = name === selectedSensor;
        return (
          <SensorMarker
            key={name}
            name={name}
            sensor={sensor}
            matrix={matrix}
            isSelected={isSelected}
            onPick={() => onSelect({ kind: "sensor", name })}
            objectRef={isSelected ? setSelectedObject : undefined}
          />
        );
      })}
      {canDrag && selectedSensor && selectedObject && sensors[selectedSensor] && (
        // Use the sensor's local axes, so the drag arrows line up with its frame lines
        <TransformControls
          ref={keepArrowsOnTheirAxes}
          object={selectedObject}
          mode={mode}
          space="local"
          size={0.7}
          onMouseUp={finishMove}
        />
      )}
    </>
  );
}
