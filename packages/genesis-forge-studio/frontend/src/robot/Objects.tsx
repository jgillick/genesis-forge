import { useThree } from "@react-three/fiber";
import { useEffect, useRef } from "react";
import * as THREE from "three";
import type { Selection } from "../builder/selection";
import type { CompleteObject, ObjectData } from "../shared/api";
import { mapValues } from "../shared/json";
import { CameraPlaced, frameBox, ViewControls } from "./camera";
import { ObjectMesh } from "./ObjectMesh";
import { objectStarts } from "./objectPlacement";

// How far the camera stands from a picked group and the robot, as a multiple of their diagonal
const DISTANCE_FACTOR = 1.5;
// Roughly the space a robot takes up, in metres. The robot itself may not be drawn yet.
const TYPICAL_ROBOT_BOUNDS = new THREE.Box3(new THREE.Vector3(-0.4, -0.3, 0), new THREE.Vector3(0.4, 0.3, 0.5));

interface ObjectsProps {
  cameraPlaced: CameraPlaced;
  objects: Record<string, ObjectData>;
  /** What an object gets for the settings the spec leaves out */
  defaults: CompleteObject;
  selected: string | null;
  onSelect: (selection: Selection) => void;
}

/** The scene's groups of objects, like obstacles, where they start. */
export function Objects({ objects, defaults, selected, onSelect, cameraPlaced }: ObjectsProps) {
  const { camera, controls } = useThree();
  const groups = useRef(new Map<string, THREE.Group>());

  const keepGroup = (name: string, group: THREE.Group | null) => {
    if (group) groups.current.set(name, group);
    else groups.current.delete(name);
  };

  // Objects usually start metres from the robot, outside the view. Picking a group moves the camera
  // to show the group and the robot. Editing the group afterwards doesn't move the camera.
  useEffect(() => {
    const group = selected ? groups.current.get(selected) : undefined;
    if (!group || !controls) return;
    const box = new THREE.Box3().setFromObject(group).union(TYPICAL_ROBOT_BOUNDS);
    frameBox(box, camera, controls as unknown as ViewControls, DISTANCE_FACTOR);
    cameraPlaced.current = true;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected, controls]);

  const completeObjects = mapValues(objects, (object) => ({ ...defaults, ...object }));
  return (
    <>
      {Object.entries(completeObjects).map(([name, object]) => (
        <group key={name} ref={(group) => keepGroup(name, group)}>
          {objectStarts(object).map((position, index) => (
            <ObjectMesh
              key={`${name}-${index}`}
              object={object}
              index={index}
              position={position}
              isSelected={selected === name}
              onPick={() => onSelect({ kind: "object", name })}
            />
          ))}
        </group>
      ))}
    </>
  );
}
