import { Html } from "@react-three/drei";
import { useEffect, useRef } from "react";
import type * as THREE from "three";
import type { SensorData } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { ACCENT_COLOR, SENSOR_COLOR } from "./colors";
import { RayLines } from "./RayLines";

// The range Genesis uses when a sensor doesn't set max_range, in metres
const DEFAULT_MAX_RANGE = 20;

interface SensorMarkerProps {
  name: string;
  sensor: SensorData;
  matrix: THREE.Matrix4;
  isSelected: boolean;
  onPick: () => void;
  /** Called with the marker's 3D object, for the gizmo to drag */
  objectRef?: (object: THREE.Object3D | null) => void;
}

/** A sensor on the robot: a small shape, its axes, and the rays it casts. */
export function SensorMarker({ name, sensor, matrix, isSelected, onPick, objectRef }: SensorMarkerProps) {
  const group = useRef<THREE.Group>(null);
  // Place the marker where the spec has the sensor, each time that changes. While the sensor is
  // dragged, the gizmo moves the marker and the spec stays as it was.
  const poseKey = matrix.elements.join(",");
  useEffect(() => {
    if (!group.current) return;
    matrix.decompose(group.current.position, group.current.quaternion, group.current.scale);
    group.current.updateMatrixWorld();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [poseKey]);
  useEffect(() => {
    objectRef?.(group.current);
    return () => objectRef?.(null);
  }, [objectRef]);

  const color = isSelected ? ACCENT_COLOR : SENSOR_COLOR;
  // A sensor casts rays when it has a pattern to cast them in
  const pattern = isPlainObject(sensor.options?.pattern) ? sensor.options.pattern : null;
  return (
    <group ref={group}>
      <mesh
        onClick={(event) => {
          event.stopPropagation();
          onPick();
        }}
      >
        {pattern ? <sphereGeometry args={[0.012, 16, 12]} /> : <boxGeometry args={[0.024, 0.024, 0.012]} />}
        <meshStandardMaterial color={color} />
      </mesh>
      <axesHelper args={[0.06]} />
      {pattern && (
        <RayLines
          pattern={pattern}
          minRange={finiteOr(sensor.options?.min_range, 0)}
          maxRange={finiteOr(sensor.options?.max_range, DEFAULT_MAX_RANGE)}
          color={color}
        />
      )}
      {isSelected && (
        <Html position={[0, 0, 0.04]} center className="sensor-label">
          {name}
        </Html>
      )}
    </group>
  );
}

/** The value if it's a finite number, and the fallback otherwise. */
const finiteOr = (value: unknown, fallback: number) =>
  typeof value === "number" && Number.isFinite(value) ? value : fallback;
