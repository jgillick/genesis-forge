// The robot in 3D, as Genesis builds it, with the spec's sensors on it
import { OrbitControls } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { Suspense, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { useBuilder } from "../builder/BuilderContext";
import type { PreviewStage } from "../shared/api";
import { Framing, VIEW_FOV } from "./camera";
import { CameraFrame } from "./CameraFrame";
import { CameraRig } from "./CameraRig";
import { LinkPanel } from "./LinkPanel";
import { LoadingOverlay } from "./LoadingOverlay";
import { Objects } from "./Objects";
import { PosingNote } from "./PosingNote";
import { RobotMesh } from "./RobotMesh";
import { SceneBackdrop } from "./SceneBackdrop";
import { Sensors } from "./Sensors";
import { Sites } from "./Sites";
import { useViewSettings } from "./useViewSettings";
import { ViewerToolbar } from "./ViewerToolbar";
import { canDrag, viewSelection } from "./viewSelection";

// Genesis is z-up
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

interface RobotViewProps {
  loading: boolean;
  /** What Genesis is doing while the robot loads */
  stage: PreviewStage | null;
  error: string | null;
  /** Links to tint, like the ones a contact manager watches */
  highlight: string[];
  /** A sensor was dragged to a new offset from its link: metres, and xyz degrees */
  onMoveSensor: (name: string, pos: number[], euler: number[]) => void;
}

export function RobotView({ loading, stage, error, highlight, onMoveSensor }: RobotViewProps) {
  const { spec, registry, preview, view, selection, select } = useBuilder();
  const settings = useViewSettings();
  const { mode, hidden, xray, toggleHidden } = settings;
  const cameraPlaced = useRef(false);
  // Set while the view looks through the spec's camera
  const [framing, setFraming] = useState<Framing | null>(null);
  // Stop looking through the spec's camera when its settings close
  const cameraSelected = selection?.kind === "scene" && selection.part === "camera";
  useEffect(() => {
    if (!cameraSelected) setFraming(null);
  }, [cameraSelected]);

  const sensors = spec.scene.sensors ?? {};
  const selected = viewSelection(selection, preview);

  // A click on empty space clears the selection only when a link is selected
  const clearSelectedLink = (event: MouseEvent) => {
    if (event.type === "click" && selected.link !== null) select(null);
  };

  return (
    <div className="viewer">
      <Canvas
        camera={{ position: [1.1, -1.3, 0.9], fov: VIEW_FOV, near: 0.01, far: 100 }}
        dpr={[1, 2]}
        onPointerMissed={clearSelectedLink}
      >
        <SceneBackdrop />
        {preview && (
          <Suspense fallback={null}>
            <RobotMesh
              preview={preview}
              selectedLink={selected.link ?? selected.site?.link ?? null}
              highlight={highlight}
              onSelect={select}
              hidden={hidden}
              xray={xray}
              cameraPlaced={cameraPlaced}
            />
            <Sites preview={preview} selected={selected.site?.name ?? null} onSelect={select} />
            <Sensors
              preview={preview}
              sensors={sensors}
              selectedSensor={selected.sensor}
              canDrag={canDrag(selected.sensor, sensors)}
              mode={mode}
              onSelect={select}
              onMoveSensor={onMoveSensor}
            />
          </Suspense>
        )}
        {registry && (
          <Objects
            cameraPlaced={cameraPlaced}
            objects={spec.scene.objects ?? {}}
            defaults={registry.defaults.object}
            selected={selected.object}
            onSelect={select}
          />
        )}
        <OrbitControls makeDefault />
        <CameraRig cameraPlaced={cameraPlaced} viewRef={view} framing={framing} onFrame={setFraming} />
      </Canvas>
      {framing && <CameraFrame aspect={framing.aspect} onClose={() => setFraming(null)} />}
      <ViewerToolbar settings={settings} />
      <LinkPanel hidden={hidden} highlight={highlight} onToggleHidden={toggleHidden} />
      {loading || error || !preview ? <LoadingOverlay error={error} stage={stage} /> : <PosingNote />}
    </div>
  );
}
