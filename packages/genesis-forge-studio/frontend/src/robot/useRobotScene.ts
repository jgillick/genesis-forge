import { useGLTF } from "@react-three/drei";
import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { api, RobotPreview } from "../shared/api";
import { linkMatrix } from "./transforms";

/** The robot's meshes, as a three.js scene with each link where Genesis posed it. */
export function useRobotScene(preview: RobotPreview): THREE.Object3D {
  const glbUrl = api.robotGlbUrl(preview.key);
  const gltf = useGLTF(glbUrl);

  // Copy the scene and its materials, so tinting a link doesn't change the loader's cached copy
  const scene = useMemo(() => {
    const copy = gltf.scene.clone(true);
    copy.traverse((object) => {
      if (object instanceof THREE.Mesh) {
        object.material = (object.material as THREE.MeshStandardMaterial).clone();
        object.material.side = THREE.DoubleSide;
      }
    });
    return copy;
  }, [gltf]);

  // Free what the last robot used. three.js keeps a material on the graphics card until the material
  // is disposed of, and the loader keeps each file until its cache is cleared.
  useEffect(
    () => () => {
      scene.traverse((object) => {
        if (object instanceof THREE.Mesh) (object.material as THREE.Material).dispose();
      });
    },
    [scene],
  );
  useEffect(() => () => useGLTF.clear(glbUrl), [glbUrl]);

  // Move each link to where Genesis posed it. The GLB has every link at the origin.
  useEffect(() => {
    for (const link of preview.links) {
      const node = scene.getObjectByName(THREE.PropertyBinding.sanitizeNodeName(link.name));
      if (!node) continue;
      node.parent?.updateWorldMatrix(true, false);
      // Genesis's poses are in the world, and a node's is relative to its parent
      const worldToParent = new THREE.Matrix4();
      if (node.parent) worldToParent.copy(node.parent.matrixWorld).invert();
      worldToParent.multiply(linkMatrix(link)).decompose(node.position, node.quaternion, node.scale);
    }
  }, [scene, preview.links]);

  return scene;
}
