import { useThree } from "@react-three/fiber";
import { MutableRefObject, useEffect } from "react";
import type * as THREE from "three";
import { CameraPlaced, fovToShow, Framing, VIEW_FOV, ViewControls } from "./camera";
import type { ViewHandle } from "./view";

interface CameraRigProps {
  cameraPlaced: CameraPlaced;
  viewRef: MutableRefObject<ViewHandle | null>;
  framing: Framing | null;
  onFrame: (framing: Framing) => void;
}

/**
 * Fills in `viewRef`, which moves the view to the spec's camera and reads where the view is.
 *
 * While the view looks through the spec's camera, it has that camera's field of view. A view that is
 * narrower than the camera's picture gets a wider field of view, so the whole picture shows.
 */
export function CameraRig({ viewRef, framing, onFrame, cameraPlaced }: CameraRigProps) {
  const { camera, controls, size } = useThree();
  const view = camera as THREE.PerspectiveCamera;
  const orbit = controls as unknown as ViewControls | null;

  useEffect(() => {
    viewRef.current = {
      lookThrough: ({ pos, lookat, fov, res }) => {
        if (!orbit) return;
        view.position.set(pos[0], pos[1], pos[2]);
        orbit.target.set(lookat[0], lookat[1], lookat[2]);
        orbit.update();
        // Send the event a drag by hand sends, so the view stops following the robot's pose
        orbit.dispatchEvent({ type: "start" });
        cameraPlaced.current = true;
        onFrame({ aspect: res[0] / res[1], fov });
      },
      current: () => ({ pos: view.position.toArray(), lookat: orbit?.target.toArray() ?? [0, 0, 0] }),
    };
    return () => {
      viewRef.current = null;
    };
  }, [viewRef, view, orbit, onFrame, cameraPlaced]);

  useEffect(() => {
    view.fov = framing ? fovToShow(framing, size.width / size.height) : VIEW_FOV;
    view.updateProjectionMatrix();
  }, [framing, size.width, size.height, view]);
  return null;
}
