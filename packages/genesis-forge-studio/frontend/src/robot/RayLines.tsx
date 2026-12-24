import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import type * as THREE from "three";
import { ignorePointer } from "./ignorePointer";
import { drawRays, newRayGeometry, RayGeometry } from "./rayGeometry";
import { useRays } from "./useRays";

const RAY_OPACITY = 0.35;
// With more rays than this, each ray is drawn fainter, so thousands of rays don't hide the robot
const CLEAR_RAYS = 400;

interface RayLinesProps {
  pattern: Record<string, unknown>;
  /** The shortest and longest distances the sensor reads, in metres */
  minRange: number;
  maxRange: number;
  color: string;
}

/**
 * The rays a sensor casts, with a dot where each ray meets the ground, which is what a height scan
 * reads. The rays come from Genesis's own pattern, so they match what the sensor casts in training.
 */
export function RayLines({ pattern, minRange, maxRange, color }: RayLinesProps) {
  const rays = useRays(pattern);
  const geometry = useMemo((): RayGeometry | null => {
    if (!rays) return null;
    return newRayGeometry(rays.starts.length);
  }, [rays]);
  useEffect(
    () => () => {
      geometry?.lines.dispose();
      geometry?.hits.dispose();
    },
    [geometry],
  );

  // Draw the rays again when the sensor moves, because where they meet the ground changes. The gizmo
  // moves the sensor without a render, so check on every frame. A new pattern has new, empty
  // geometry, which has to be filled in even if the sensor hasn't moved.
  const segments = useRef<THREE.LineSegments>(null);
  const lastDrawn = useRef<{ geometry: RayGeometry; placementKey: string } | null>(null);
  useFrame(() => {
    const marker = segments.current?.parent;
    if (!rays || !geometry || !marker) return;
    const placementKey = `${marker.matrixWorld.elements.join(",")} ${minRange} ${maxRange}`;
    const alreadyDrawn = lastDrawn.current?.geometry === geometry && lastDrawn.current.placementKey === placementKey;
    if (alreadyDrawn) return;
    lastDrawn.current = { geometry, placementKey };
    drawRays(rays, geometry, marker.matrixWorld, minRange, maxRange);
  });

  if (!rays || !geometry) return null;
  // Fade the rays as their number grows past CLEAR_RAYS
  const fade = Math.min(1, Math.sqrt(CLEAR_RAYS / rays.starts.length));
  return (
    <>
      <lineSegments ref={segments} geometry={geometry.lines} raycast={ignorePointer}>
        <lineBasicMaterial color={color} transparent opacity={RAY_OPACITY * fade} />
      </lineSegments>
      <points geometry={geometry.hits} raycast={ignorePointer}>
        <pointsMaterial color={color} size={4} sizeAttenuation={false} />
      </points>
    </>
  );
}
