import type { ThreeEvent } from "@react-three/fiber";
import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import type { Selection } from "../builder/selection";
import type { RobotPreview } from "../shared/api";
import type { CameraPlaced } from "./camera";
import { HOVER_GLOW, NO_GLOW, SELECTED_GLOW } from "./colors";
import { ignorePointer } from "./ignorePointer";
import { useFitCamera } from "./useFitCamera";
import { useRobotScene } from "./useRobotScene";

const XRAY_OPACITY = 0.2;

interface RobotMeshProps {
  preview: RobotPreview;
  selectedLink: string | null;
  highlight: string[];
  onSelect: (selection: Selection) => void;
  hidden: Set<string>;
  xray: boolean;
  cameraPlaced: CameraPlaced;
}

/** The robot's meshes, posed, tinted and clickable by link. */
export function RobotMesh({ preview, selectedLink, highlight, onSelect, hidden, xray, cameraPlaced }: RobotMeshProps) {
  const scene = useRobotScene(preview);
  const [hovered, setHovered] = useState<string | null>(null);

  // The loader strips characters like "." from node names, so links are found by the stripped name
  const linkByNodeName = useMemo(
    () => new Map(preview.links.map((link) => [THREE.PropertyBinding.sanitizeNodeName(link.name), link.name])),
    [preview],
  );

  /** The name of the link a mesh belongs to, which is the closest node above it that is a link. */
  const linkOf = (object: THREE.Object3D): string | null => {
    let node: THREE.Object3D | null = object;
    while (node) {
      const name = linkByNodeName.get(node.name);
      if (name) return name;
      node = node.parent;
    }
    return null;
  };

  const glowOf = (link: string | null) => {
    if (link === selectedLink) return SELECTED_GLOW;
    if (link === hovered) return HOVER_GLOW;
    return highlight.includes(link ?? "") ? HOVER_GLOW : NO_GLOW;
  };

  // Update how each link looks after every render: hidden, see-through or tinted
  useEffect(() => {
    scene.traverse((object) => {
      if (!(object instanceof THREE.Mesh)) return;
      const link = linkOf(object);
      const material = object.material as THREE.MeshStandardMaterial;
      object.visible = !hidden.has(link ?? "");
      // Clicks go through hidden and see-through links, to the sensors behind them
      object.raycast = object.visible && !xray ? THREE.Mesh.prototype.raycast : ignorePointer;
      if (material.transparent !== xray) {
        material.transparent = xray;
        material.opacity = xray ? XRAY_OPACITY : 1;
        material.depthWrite = !xray;
        material.needsUpdate = true;
      }
      material.emissive.copy(glowOf(link));
    });
  });

  useFitCamera(scene, preview.key, preview.links, cameraPlaced);

  return (
    <primitive
      object={scene}
      onPointerOver={(event: ThreeEvent<PointerEvent>) => {
        event.stopPropagation();
        setHovered(linkOf(event.object));
      }}
      onPointerOut={() => setHovered(null)}
      onClick={(event: ThreeEvent<MouseEvent>) => {
        event.stopPropagation();
        const link = linkOf(event.object);
        if (link) onSelect({ kind: "link", name: link });
      }}
    />
  );
}
