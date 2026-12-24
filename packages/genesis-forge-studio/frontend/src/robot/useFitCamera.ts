import { useThree } from "@react-three/fiber";
import { useEffect, useRef } from "react";
import * as THREE from "three";
import type { RobotLink } from "../shared/api";
import { CameraPlaced, frameBox, ViewControls } from "./camera";

// How far the camera stands from the robot, as a multiple of the robot's diagonal
const DISTANCE_FACTOR = 1.6;
// The camera follows the robot once its center moves by this fraction of the robot's size
const RECENTER_FRACTION = 0.25;

/**
 * Point the camera at a robot, from far enough to see all of it. The robot is shown before Genesis
 * has posed it, so the camera follows each new pose until someone moves the camera by hand.
 */
export function useFitCamera(robot: THREE.Object3D, key: string, links: RobotLink[], cameraPlaced: CameraPlaced) {
  const { camera, controls } = useThree();
  const orbit = controls as unknown as ViewControls | null;
  // The key of the robot that was showing when the camera was last moved by hand
  const movedByHand = useRef<string | null>(null);
  const aimedAt = useRef<{ key: string; center: THREE.Vector3 } | null>(null);

  useEffect(() => {
    if (!orbit) return;
    const onStart = () => {
      movedByHand.current = key;
    };
    orbit.addEventListener("start", onStart);
    return () => orbit.removeEventListener("start", onStart);
  }, [orbit, key]);

  // Runs again when `links` changes, which is when the robot has a new pose
  useEffect(() => {
    if (!orbit || movedByHand.current === key) return;
    const box = new THREE.Box3().setFromObject(robot);
    const center = box.getCenter(new THREE.Vector3());
    const diagonal = box.getSize(new THREE.Vector3()).length();

    // Don't move the camera for small changes, like one joint moving
    const aimed = aimedAt.current;
    const distanceMoved = aimed?.key === key ? aimed.center.distanceTo(center) : Infinity;
    if (distanceMoved < diagonal * RECENTER_FRACTION) return;
    aimedAt.current = { key, center };

    // Leave the camera alone if something was picked while the first robot was loading
    if (!aimed && cameraPlaced.current) return;
    frameBox(box, camera, orbit, DISTANCE_FACTOR);
  }, [robot, key, links, camera, orbit, cameraPlaced]);
}
