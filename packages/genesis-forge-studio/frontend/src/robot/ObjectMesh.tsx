import * as THREE from "three";
import type { CompleteObject } from "../shared/api";
import { NO_GLOW, SELECTED_GLOW } from "./colors";

// Genesis's own gray, as RGBA
const DEFAULT_OBJECT_COLOR = [0.6, 0.6, 0.6, 1];

interface ObjectMeshProps {
  object: CompleteObject;
  /** The object's place in its group, which picks its color */
  index: number;
  position: [number, number, number];
  isSelected: boolean;
  onPick: () => void;
}

/** One object of a group. */
export function ObjectMesh({ object, index, position, isSelected, onPick }: ObjectMeshProps) {
  const { shape, colors, size, radius, height } = object;
  const color = colors.length ? colors[index % colors.length] : DEFAULT_OBJECT_COLOR;
  const opacity = color[3] ?? 1;
  return (
    <mesh
      position={position}
      // Genesis's cylinders stand along z, and three's along y
      rotation={shape === "Cylinder" ? [Math.PI / 2, 0, 0] : [0, 0, 0]}
      onClick={(event) => {
        event.stopPropagation();
        onPick();
      }}
    >
      {shape === "Box" && <boxGeometry args={[size[0], size[1], size[2]]} />}
      {shape === "Sphere" && <sphereGeometry args={[radius, 24, 16]} />}
      {shape === "Cylinder" && <cylinderGeometry args={[radius, radius, height, 24]} />}
      <meshStandardMaterial
        color={new THREE.Color(color[0], color[1], color[2])}
        transparent={opacity < 1}
        opacity={opacity}
        emissive={isSelected ? SELECTED_GLOW : NO_GLOW}
        // Keep the glow faint, so the object's own color still shows
        emissiveIntensity={0.3}
      />
    </mesh>
  );
}
