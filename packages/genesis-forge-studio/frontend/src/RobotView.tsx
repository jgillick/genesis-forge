// The robot in 3D, as Genesis builds it, with the spec's sensors on it
import { Grid, Html, OrbitControls, TransformControls, useGLTF } from "@react-three/drei";
import { Canvas, ThreeEvent, useFrame, useThree } from "@react-three/fiber";
import { MutableRefObject, Suspense, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { api, ObjectData, PreviewStage, Rays, RobotLink, RobotPreview, RobotSite, SensorData } from "./api";
import type { ScenePart } from "./selection";
import { isPlainObject } from "./spec";
import { Stage, StageList } from "./Stages";

// Genesis is z-up
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

// What Genesis does to show a robot, the first time: start, build it, and send its meshes over
const PREVIEW_STAGES: Stage[] = [
  { id: "starting", label: "Starting Genesis" },
  {
    id: "building",
    label: "Building the robot",
    hint: "Genesis compiles its simulator the first time, which can take a minute or two.",
  },
  { id: "exporting", label: "Sending it to the 3D view" },
];

// The 3D view's own field of view, when it isn't looking through the spec's camera
const VIEW_FOV = 40;

/** A camera as the spec places it: where it is, what it looks at, and its picture. */
export interface CameraPlacement {
  pos: number[];
  lookat: number[];
  /** Vertical, in degrees */
  fov: number;
  res: number[];
}

/** What the rest of the builder can do with the 3D view's camera. */
export interface ViewHandle {
  /** Look from where the spec's camera does, framing what it records */
  lookThrough: (camera: CameraPlacement) => void;
  /** Where the view is looking from and at, now */
  current: () => { pos: number[]; lookat: number[] };
}

/** The sensors offered first for adding to a link; any other comes from the sensor's own type */
export const QUICK_SENSORS = ["IMU", "Raycaster", "Contact"];
// Rays are drawn this long at most, so a 20 m lidar doesn't dwarf the robot; where one meets
// the ground further out, its dot still shows where
const MAX_RAY_LENGTH = 1.0;
// How many rays are drawn at full strength; more are fainter, so a lidar's thousands don't
// hide the robot behind them
const CLEAR_RAYS = 400;
// What Genesis casts to when a sensor doesn't say
const DEFAULT_MAX_RANGE = 20;

/** Whether a sensor casts rays, which it does when it has a pattern to cast them in. */
const castsRays = (sensor: SensorData) => isPlainObject(sensor.options?.pattern);

const HOVER_COLOR = new THREE.Color("#f08a3c").multiplyScalar(0.25);
const SELECTED_COLOR = new THREE.Color("#f08a3c").multiplyScalar(0.55);
const XRAY_OPACITY = 0.2;

export type Selection =
  | { kind: "link"; name: string }
  /** A <site> of an MJCF robot, by name */
  | { kind: "site"; name: string }
  | { kind: "sensor"; name: string }
  /** A group of objects in the scene, like obstacles, by name */
  | { kind: "object"; name: string }
  /** A manager, and maybe one of its items, like a reward, by name */
  | { kind: "manager"; id: string; item?: string }
  | { kind: "scene"; part: ScenePart }
  | null;

/** Where to add a sensor: on a link (null means the first link), or on an MJCF site. */
export type Mount = { link: string | null } | { site: string };

interface RobotViewProps {
  preview: RobotPreview | null;
  loading: boolean;
  /** What Genesis is doing while it loads */
  stage: PreviewStage | null;
  error: string | null;
  sensors: Record<string, SensorData>;
  /** Groups of objects in the scene, drawn where they start */
  objects: Record<string, ObjectData>;
  selection: Selection;
  onSelect: (selection: Selection) => void;
  /** A sensor dragged to a new offset from its link: metres, and xyz degrees */
  onMoveSensor: (name: string, pos: number[], euler: number[]) => void;
  onAddSensor: (mount: Mount, type: string) => void;
  /** Links to tint, like the ones a contact manager watches */
  highlight: string[];
  /** Filled in with what can be done with the view's camera */
  viewRef: MutableRefObject<ViewHandle | null>;
}

/**
 * True once something other than the robot has aimed the view's camera: an object that was
 * picked, or the spec's camera. A robot that finishes loading after that leaves the view alone.
 */
type CameraPlaced = MutableRefObject<boolean>;

export function RobotView(props: RobotViewProps) {
  const { preview, loading, stage, error, selection, onSelect } = props;
  const [mode, setMode] = useState<"translate" | "rotate">("translate");
  const cameraPlaced = useRef(false);
  const [showLinks, setShowLinks] = useState(false);
  // View settings only, to reach sensors behind a panel. They aren't saved in the spec.
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [xray, setXray] = useState(false);
  // The spec camera's picture being looked through: its shape, and how wide it sees
  const [framing, setFraming] = useState<{ aspect: number; fov: number } | null>(null);
  // It's the camera panel's, so it goes when that does
  const onCamera = selection?.kind === "scene" && selection.part === "camera";
  useEffect(() => {
    if (!onCamera) setFraming(null);
  }, [onCamera]);
  const selectedLink = selection?.kind === "link" ? selection.name : null;
  const selectedSite = selection?.kind === "site" ? preview?.sites.find((s) => s.name === selection.name) : undefined;
  const selectedSensor = selection?.kind === "sensor" ? selection.name : null;
  // A sensor on a site goes where the site is, so there's nothing to drag
  const movable = selectedSensor !== null && !props.sensors[selectedSensor]?.site;
  const sitesOn = (link: string) => preview?.sites.filter((s) => s.link === link) ?? [];

  const toggleHidden = (link: string) => {
    const next = new Set(hidden);
    if (!next.delete(link)) next.add(link);
    setHidden(next);
  };

  return (
    <div className="viewer">
      <Canvas
        camera={{ position: [1.1, -1.3, 0.9], fov: VIEW_FOV, near: 0.01, far: 100 }}
        dpr={[1, 2]}
        onPointerMissed={(e) => e.type === "click" && selection?.kind === "link" && onSelect(null)}
      >
        <color
          attach="background"
          args={[getComputedStyle(document.documentElement).getPropertyValue("--surface-2").trim() || "#f0efec"]}
        />
        <hemisphereLight args={["#ffffff", "#8a877f", 1.4]} />
        <directionalLight position={[2, -3, 5]} intensity={1.6} />
        <Grid
          rotation={[Math.PI / 2, 0, 0]}
          args={[10, 10]}
          cellSize={0.1}
          sectionSize={1}
          cellColor="#9b988f"
          sectionColor="#6d6a63"
          fadeDistance={8}
          infiniteGrid
        />
        <axesHelper args={[0.25]} />
        {preview && (
          <Suspense fallback={null}>
            <Robot
              {...props}
              preview={preview}
              selectedLink={selectedLink ?? selectedSite?.link ?? null}
              hidden={hidden}
              xray={xray}
              cameraPlaced={cameraPlaced}
            />
            <Sites preview={preview} selected={selectedSite?.name ?? null} onSelect={onSelect} />
            <Sensors {...props} preview={preview} selectedSensor={selectedSensor} movable={movable} mode={mode} />
          </Suspense>
        )}
        <Objects
          cameraPlaced={cameraPlaced}
          objects={props.objects}
          selected={selection?.kind === "object" ? selection.name : null}
          onSelect={onSelect}
        />
        <OrbitControls makeDefault />
        <CameraRig cameraPlaced={cameraPlaced} viewRef={props.viewRef} framing={framing} onFrame={setFraming} />
      </Canvas>
      {framing && (
        <div className="camera-frame" style={{ "--aspect": framing.aspect } as React.CSSProperties}>
          <span className="camera-frame-label">
            What the camera records
            <button
              aria-label="Stop looking through the camera"
              title="Stop looking through the camera"
              onClick={() => setFraming(null)}
            >
              ×
            </button>
          </span>
        </div>
      )}

      <div className="viewer-toolbar">
        {movable && (
          <div className="segmented" role="group" aria-label="Gizmo">
            <button className={mode === "translate" ? "on" : ""} onClick={() => setMode("translate")}>
              Move
            </button>
            <button className={mode === "rotate" ? "on" : ""} onClick={() => setMode("rotate")}>
              Rotate
            </button>
          </div>
        )}
        {selectedLink && (
          <div className="segmented" role="group" aria-label={`Add a sensor to ${selectedLink}`}>
            <span className="segmented-label">Add to {selectedLink}:</span>
            {QUICK_SENSORS.map((type) => (
              <button key={type} onClick={() => props.onAddSensor({ link: selectedLink }, type)}>
                {type}
              </button>
            ))}
          </div>
        )}
        {selectedSite && !selectedSite.problem && (
          <div className="segmented" role="group" aria-label={`Add a sensor to the site ${selectedSite.name}`}>
            <span className="segmented-label">Add to {selectedSite.name}:</span>
            {QUICK_SENSORS.map((type) => (
              <button key={type} onClick={() => props.onAddSensor({ site: selectedSite.name }, type)}>
                {type}
              </button>
            ))}
          </div>
        )}
        {selectedLink && (
          <div className="segmented">
            <button
              title="Hide this link to get at what's under it"
              onClick={() => {
                toggleHidden(selectedLink);
                onSelect(null);
              }}
            >
              Hide
            </button>
          </div>
        )}
        {!selection && preview && (
          <span className="viewer-hint">
            Click a link{preview.sites.length > 0 && " or a site"} to add a sensor to it
          </span>
        )}
        {preview && (
          <div className="segmented viewer-view" role="group" aria-label="View">
            {hidden.size > 0 && <button onClick={() => setHidden(new Set())}>Show {hidden.size} hidden</button>}
            <button
              className={xray ? "on" : ""}
              title="See through the robot. Pick links from the list while it's on."
              onClick={() => setXray(!xray)}
            >
              X-ray
            </button>
          </div>
        )}
      </div>

      {preview && (
        <div className={`link-panel${showLinks ? " open" : ""}`}>
          <button className="panel-title as-button" onClick={() => setShowLinks(!showLinks)}>
            <span>
              {preview.links.length} links · {preview.n_dofs} dofs
              {preview.sites.length > 0 && ` · ${preview.sites.length} site${preview.sites.length === 1 ? "" : "s"}`}
            </span>
            <span className="muted">{showLinks ? "Hide" : "Show"}</span>
          </button>
          {showLinks && (
            <ul className="link-tree">
              {linkTree(preview.links).map(({ link, depth }) => [
                <li key={link.name} className={hidden.has(link.name) ? "hidden-link" : ""}>
                  <button
                    className={link.name === selectedLink ? "selected" : ""}
                    style={{ paddingLeft: 10 + depth * 14 }}
                    onClick={() => onSelect({ kind: "link", name: link.name })}
                  >
                    {link.name}
                    {props.highlight.includes(link.name) && (
                      <span
                        className="dot status-running"
                        title="Matched by what you're editing, or watched for contact"
                      />
                    )}
                  </button>
                  <button
                    className="link-visibility"
                    aria-label={`${hidden.has(link.name) ? "Show" : "Hide"} ${link.name}`}
                    onClick={() => toggleHidden(link.name)}
                  >
                    {hidden.has(link.name) ? "show" : "hide"}
                  </button>
                </li>,
                ...sitesOn(link.name).map((site) => (
                  <li key={`site:${site.name}`}>
                    <button
                      className={site.name === selectedSite?.name ? "selected" : ""}
                      style={{ paddingLeft: 10 + (depth + 1) * 14 }}
                      onClick={() => onSelect({ kind: "site", name: site.name })}
                    >
                      ◆ {site.name}
                    </button>
                  </li>
                )),
              ])}
            </ul>
          )}
        </div>
      )}

      {(loading || error || !preview) && (
        <div className={`viewer-overlay${error ? " error" : ""}`}>
          {error ? (
            <>
              <strong>Genesis couldn't build the robot</strong>
              <span className="mono">{error}</span>
            </>
          ) : stage?.stage ? (
            <StageList stages={PREVIEW_STAGES} current={stage.stage} since={stage.stage_at} />
          ) : (
            <span>Loading the robot…</span>
          )}
        </div>
      )}
    </div>
  );
}

/** Where each object of a group starts, before an event moves it, as the server's ObjectSpec.start. */
function objectStarts(obj: ObjectData): [number, number, number][] {
  const { shape, size = [0.1, 0.1, 0.1], radius = 0.05, height = 0.1, count = 1 } = obj;
  const halfHeight = shape === "Box" ? size[2] / 2 : shape === "Cylinder" ? height / 2 : radius;
  const [x, y, z] = obj.pos ?? [1, 0, halfHeight];
  const spacing = (shape === "Box" ? size[0] : 2 * radius) + 0.4;
  return Array.from({ length: Math.max(1, count) }, (_, i) => [x + i * spacing, y, z]);
}

const BLACK = new THREE.Color(0, 0, 0);

function Objects({
  objects,
  selected,
  onSelect,
  cameraPlaced,
}: {
  cameraPlaced: CameraPlaced;
  objects: Record<string, ObjectData>;
  selected: string | null;
  onSelect: (s: Selection) => void;
}) {
  const { camera, controls } = useThree();
  const groups = useRef(new Map<string, THREE.Group>());
  // Objects usually start metres from the robot, out of the robot's view, so picking a group
  // frames it with the robot. Only when it's picked, so changing it doesn't swing the camera.
  useEffect(() => {
    const group = selected ? groups.current.get(selected) : undefined;
    if (!group || !controls) return;
    // Roughly where the robot stands, as the robot itself may not be drawn yet
    const robot = new THREE.Box3(new THREE.Vector3(-0.4, -0.3, 0), new THREE.Vector3(0.4, 0.3, 0.5));
    const box = new THREE.Box3().setFromObject(group).union(robot);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length();
    const orbit = controls as unknown as { target: THREE.Vector3; update: () => void };
    orbit.target.copy(center);
    camera.position.copy(center).add(new THREE.Vector3(1, -1.2, 0.8).normalize().multiplyScalar(size * 1.5));
    orbit.update();
    cameraPlaced.current = true;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected, controls]);
  return (
    <>
      {Object.entries(objects).map(([name, obj]) => {
        const { shape, size = [0.1, 0.1, 0.1], radius = 0.05, height = 0.1, colors = [] } = obj;
        const meshes = objectStarts(obj).map((pos, i) => {
          const color = colors.length ? colors[i % colors.length] : [0.6, 0.6, 0.6, 1];
          return (
            <mesh
              key={`${name}-${i}`}
              position={pos}
              // Genesis's cylinders stand along z, and three's along y
              rotation={shape === "Cylinder" ? [Math.PI / 2, 0, 0] : [0, 0, 0]}
              onClick={(e) => {
                e.stopPropagation();
                onSelect({ kind: "object", name });
              }}
            >
              {shape === "Box" && <boxGeometry args={[size[0], size[1], size[2]]} />}
              {shape === "Sphere" && <sphereGeometry args={[radius, 24, 16]} />}
              {shape === "Cylinder" && <cylinderGeometry args={[radius, radius, height, 24]} />}
              <meshStandardMaterial
                color={new THREE.Color(color[0], color[1], color[2])}
                transparent={(color[3] ?? 1) < 1}
                opacity={color[3] ?? 1}
                emissive={selected === name ? SELECTED_COLOR : BLACK}
                // Keep the highlight faint, so the object's own color still shows
                emissiveIntensity={0.3}
              />
            </mesh>
          );
        });
        return (
          <group key={name} ref={(g) => void (g ? groups.current.set(name, g) : groups.current.delete(name))}>
            {meshes}
          </group>
        );
      })}
    </>
  );
}

/** The links in tree order, each with its depth. */
function linkTree(links: RobotLink[]): { link: RobotLink; depth: number }[] {
  const out: { link: RobotLink; depth: number }[] = [];
  const visit = (parent: number, depth: number) => {
    for (const link of links.filter((l) => l.parent === parent)) {
      out.push({ link, depth });
      visit(link.index, depth + 1);
    }
  };
  visit(-1, 0);
  return out;
}

function linkMatrix(link: RobotLink): THREE.Matrix4 {
  const [w, x, y, z] = link.quat;
  return new THREE.Matrix4().compose(
    new THREE.Vector3(...link.pos),
    new THREE.Quaternion(x, y, z, w),
    new THREE.Vector3(1, 1, 1),
  );
}

// Genesis turns a sensor's euler_offset into a rotation as roll, then pitch, then yaw
const eulerOrder = "ZYX";
const DEG = Math.PI / 180;

function sensorMatrix(link: RobotLink, sensor: SensorData): THREE.Matrix4 {
  const [px, py, pz] = sensor.pos_offset ?? [0, 0, 0];
  const [rx, ry, rz] = sensor.euler_offset ?? [0, 0, 0];
  const offset = new THREE.Matrix4().compose(
    new THREE.Vector3(px, py, pz),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(rx * DEG, ry * DEG, rz * DEG, eulerOrder)),
    new THREE.Vector3(1, 1, 1),
  );
  return linkMatrix(link).multiply(offset);
}

/** A site's pose on its link as a sensor's offsets: metres, and roll, pitch and yaw in degrees. */
export function siteOffsets(site: RobotSite): { pos_offset: number[]; euler_offset: number[] } {
  const [w, x, y, z] = site.quat;
  const euler = new THREE.Euler().setFromQuaternion(new THREE.Quaternion(x, y, z, w), eulerOrder);
  return {
    pos_offset: site.pos.map((v) => round(v, 4)),
    euler_offset: [euler.x, euler.y, euler.z].map((v) => round(v / DEG, 2)),
  };
}

/** Where a site is in the world, or null if it's on no link the robot has. */
function siteMatrix(links: Map<string, RobotLink>, site: RobotSite): THREE.Matrix4 | null {
  const link = links.get(site.link ?? "");
  if (!link) return null;
  const [w, x, y, z] = site.quat;
  const offset = new THREE.Matrix4().compose(
    new THREE.Vector3(...site.pos),
    new THREE.Quaternion(x, y, z, w),
    new THREE.Vector3(1, 1, 1),
  );
  return linkMatrix(link).multiply(offset);
}

function Robot({
  preview,
  selectedLink,
  highlight,
  onSelect,
  hidden,
  xray,
  cameraPlaced,
}: RobotViewProps & {
  preview: RobotPreview;
  selectedLink: string | null;
  hidden: Set<string>;
  xray: boolean;
  cameraPlaced: CameraPlaced;
}) {
  const gltf = useGLTF(api.robotGlbUrl(preview.key));
  const [hovered, setHovered] = useState<string | null>(null);

  // The loader strips characters like "." from node names, so links are found by the stripped name
  const byNodeName = useMemo(
    () => new Map(preview.links.map((l) => [THREE.PropertyBinding.sanitizeNodeName(l.name), l.name])),
    [preview],
  );

  // A copy with materials of its own, so links can be tinted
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

  // Every preview has its own meshes and materials, which three.js keeps on the graphics card until
  // they're disposed of
  useEffect(
    () => () => {
      scene.traverse((object) => {
        if (object instanceof THREE.Mesh) (object.material as THREE.Material).dispose();
      });
    },
    [scene],
  );
  const glbUrl = api.robotGlbUrl(preview.key);
  useEffect(() => () => useGLTF.clear(glbUrl), [glbUrl]);

  // The GLB is built at the origin; each link goes where Genesis posed it
  useEffect(() => {
    const parentInverse = new THREE.Matrix4();
    for (const link of preview.links) {
      const node = scene.getObjectByName(THREE.PropertyBinding.sanitizeNodeName(link.name));
      if (!node) continue;
      node.parent?.updateWorldMatrix(true, false);
      parentInverse.copy(node.parent?.matrixWorld ?? new THREE.Matrix4()).invert();
      parentInverse.multiply(linkMatrix(link)).decompose(node.position, node.quaternion, node.scale);
    }
  }, [scene, preview.links]);

  useEffect(() => {
    scene.traverse((object) => {
      if (!(object instanceof THREE.Mesh)) return;
      const link = linkOf(object);
      const material = object.material as THREE.MeshStandardMaterial;
      object.visible = !hidden.has(link ?? "");
      // Clicks go through hidden and see-through links, to the sensors behind them
      object.raycast = object.visible && !xray ? THREE.Mesh.prototype.raycast : () => {};
      if (material.transparent !== xray) {
        material.transparent = xray;
        material.opacity = xray ? XRAY_OPACITY : 1;
        material.depthWrite = !xray;
        material.needsUpdate = true;
      }
      material.emissive.copy(
        link === selectedLink
          ? SELECTED_COLOR
          : link === hovered
            ? HOVER_COLOR
            : highlight.includes(link ?? "")
              ? HOVER_COLOR
              : new THREE.Color(0, 0, 0),
      );
    });
  });

  function linkOf(object: THREE.Object3D | null): string | null {
    for (let o = object; o; o = o.parent) {
      const name = byNodeName.get(o.name);
      if (name) return name;
    }
    return null;
  }

  useFitCamera(scene, preview.key, preview.links, cameraPlaced);

  return (
    <primitive
      object={scene}
      onPointerOver={(e: ThreeEvent<PointerEvent>) => {
        e.stopPropagation();
        setHovered(linkOf(e.object));
      }}
      onPointerOut={() => setHovered(null)}
      onClick={(e: ThreeEvent<MouseEvent>) => {
        e.stopPropagation();
        const link = linkOf(e.object);
        if (link) onSelect({ kind: "link", name: link });
      }}
    />
  );
}

/**
 * Moves the view to where the spec's camera is, and reads back where the view is. While looking
 * through it, the view sees as wide as the camera does, and wider if the view is narrower than
 * the camera's picture, so all of the picture shows.
 */
function CameraRig({
  viewRef,
  framing,
  onFrame,
  cameraPlaced,
}: {
  cameraPlaced: CameraPlaced;
  viewRef: MutableRefObject<ViewHandle | null>;
  framing: { aspect: number; fov: number } | null;
  onFrame: (framing: { aspect: number; fov: number }) => void;
}) {
  const { camera, controls, size } = useThree();
  const view = camera as THREE.PerspectiveCamera;
  const orbit = controls as unknown as
    (THREE.EventDispatcher<{ start: object }> & { target: THREE.Vector3; update: () => void }) | null;

  useEffect(() => {
    viewRef.current = {
      lookThrough: ({ pos, lookat, fov, res }) => {
        if (!orbit) return;
        view.position.set(pos[0], pos[1], pos[2]);
        orbit.target.set(lookat[0], lookat[1], lookat[2]);
        orbit.update();
        // Counts as moving it by hand, so the view stops following the robot's pose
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
    let fov = VIEW_FOV;
    if (framing) {
      const widen = Math.max(1, framing.aspect / (size.width / size.height));
      fov = (2 * Math.atan(Math.tan((framing.fov * Math.PI) / 360) * widen) * 180) / Math.PI;
    }
    view.fov = fov;
    view.updateProjectionMatrix();
  }, [framing, size.width, size.height, view]);
  return null;
}

/**
 * Point the camera at a robot, from far enough to see all of it. It's shown before Genesis has
 * posed it, so the camera follows each new pose until it's moved by hand.
 */
function useFitCamera(object: THREE.Object3D, key: string, links: RobotPreview["links"], cameraPlaced: CameraPlaced) {
  const { camera, controls } = useThree();
  const movedByHand = useRef<string | null>(null);
  const aimedAt = useRef<{ key: string; center: THREE.Vector3 } | null>(null);
  useEffect(() => {
    if (!controls) return;
    const orbit = controls as unknown as THREE.EventDispatcher<{ start: object }>;
    const onStart = () => (movedByHand.current = key);
    orbit.addEventListener("start", onStart);
    return () => orbit.removeEventListener("start", onStart);
  }, [controls, key]);
  useEffect(() => {
    if (!controls || movedByHand.current === key) return;
    const box = new THREE.Box3().setFromObject(object);
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length();
    // Don't move the camera for small changes, like one joint moving
    const aimed = aimedAt.current;
    if (aimed?.key === key && aimed.center.distanceTo(center) < size * 0.25) return;
    aimedAt.current = { key, center };
    // The first robot to load doesn't take the view from what was picked while it was loading
    if (!aimed && cameraPlaced.current) return;
    const target = controls as unknown as { target: THREE.Vector3; update: () => void };
    target.target.copy(center);
    camera.position.copy(center).add(new THREE.Vector3(1, -1.2, 0.8).normalize().multiplyScalar(size * 1.6));
    target.update();
  }, [object, key, links, camera, controls, cameraPlaced]);
}

function Sensors({
  preview,
  sensors,
  selectedSensor,
  movable,
  mode,
  onSelect,
  onMoveSensor,
}: RobotViewProps & {
  preview: RobotPreview;
  selectedSensor: string | null;
  movable: boolean;
  mode: "translate" | "rotate";
}) {
  const links = useMemo(() => new Map(preview.links.map((l) => [l.name, l])), [preview]);
  const [selectedObject, setSelectedObject] = useState<THREE.Object3D | null>(null);

  const finishMove = () => {
    if (!selectedObject || !selectedSensor) return;
    const sensor = sensors[selectedSensor];
    const link = links.get(sensor?.link ?? "") ?? preview.links[0];
    // The sensor's pose relative to its link is what the spec keeps
    const offset = linkMatrix(link).invert().multiply(selectedObject.matrixWorld);
    const pos = new THREE.Vector3();
    const quat = new THREE.Quaternion();
    offset.decompose(pos, quat, new THREE.Vector3());
    const euler = new THREE.Euler().setFromQuaternion(quat, eulerOrder);
    onMoveSensor(
      selectedSensor,
      pos.toArray().map((v) => round(v, 4)),
      [euler.x, euler.y, euler.z].map((v) => round(v / DEG, 2)),
    );
  };

  const sites = useMemo(() => new Map(preview.sites.map((s) => [s.name, s])), [preview]);
  /** Where a sensor is: on its site, or at its offset from its link. Null for a site the robot doesn't have. */
  const matrixOf = (sensor: SensorData) => {
    if (!sensor.site) return sensorMatrix(links.get(sensor.link ?? "") ?? preview.links[0], sensor);
    const site = sites.get(sensor.site);
    return site ? siteMatrix(links, site) : null;
  };

  return (
    <>
      {Object.entries(sensors).map(([name, sensor]) => {
        const matrix = matrixOf(sensor);
        if (!matrix) return null;
        const selected = name === selectedSensor;
        return (
          <SensorMarker
            key={name}
            name={name}
            sensor={sensor}
            matrix={matrix}
            selected={selected}
            onPick={() => onSelect({ kind: "sensor", name })}
            objectRef={selected ? setSelectedObject : undefined}
          />
        );
      })}
      {movable && selectedSensor && selectedObject && sensors[selectedSensor] && (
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

/** The robot's MJCF sites, as small diamonds to click, to put a sensor on one. */
function Sites({
  preview,
  selected,
  onSelect,
}: {
  preview: RobotPreview;
  selected: string | null;
  onSelect: (s: Selection) => void;
}) {
  const links = useMemo(() => new Map(preview.links.map((l) => [l.name, l])), [preview]);
  const [hovered, setHovered] = useState<string | null>(null);
  return (
    <>
      {preview.sites.map((site) => {
        const matrix = siteMatrix(links, site);
        if (!matrix) return null;
        const position = new THREE.Vector3().setFromMatrixPosition(matrix);
        const on = site.name === selected;
        return (
          <group key={site.name} position={position}>
            <mesh
              onClick={(e) => {
                e.stopPropagation();
                onSelect({ kind: "site", name: site.name });
              }}
              onPointerOver={(e) => {
                e.stopPropagation();
                setHovered(site.name);
              }}
              onPointerOut={() => setHovered(null)}
            >
              <octahedronGeometry args={[on ? 0.011 : 0.008]} />
              <meshStandardMaterial color={on ? "#f08a3c" : site.problem ? "#9b988f" : "#8a5cd6"} />
            </mesh>
            {(on || hovered === site.name) && (
              <Html position={[0, 0, 0.03]} center className="sensor-label">
                {site.name}
              </Html>
            )}
          </group>
        );
      })}
    </>
  );
}

type GizmoHandle = THREE.Object3D & { tag?: string };
type GizmoGroups = Record<string, THREE.Object3D>;
const patchedGizmos = new WeakSet<THREE.Object3D>();

/**
 * The gizmo turns each move arrow to whichever end of its axis faces the camera, so an arrow can
 * point the opposite way to the sensor's frame line for that axis. Put them back on the positive ends.
 */
function keepArrowsOnTheirAxes(controls: unknown) {
  const gizmo = (
    controls as { gizmo?: THREE.Object3D & { mode: string; picker: GizmoGroups; gizmo: GizmoGroups } } | null
  )?.gizmo;
  if (!gizmo || patchedGizmos.has(gizmo)) return;
  patchedGizmos.add(gizmo);
  const update = gizmo.updateMatrixWorld;
  gizmo.updateMatrixWorld = (force?: boolean) => {
    update(force);
    if (gizmo.mode !== "translate") return;
    for (const handle of [...gizmo.picker.translate.children, ...gizmo.gizmo.translate.children] as GizmoHandle[]) {
      const { scale } = handle;
      // An axis pointing straight at the camera is shrunk to nothing, and stays that way
      if (Math.abs(scale.x) < 1e-9) continue;
      // Each arrow has a copy for the negative end
      if (handle.tag === "fwd") handle.visible = true;
      if (handle.tag === "bwd") handle.visible = false;
      scale.set(Math.abs(scale.x), Math.abs(scale.y), Math.abs(scale.z));
      handle.updateMatrixWorld(true);
    }
  };
}

const round = (value: number, places: number) => {
  const rounded = Number(value.toFixed(places));
  return Object.is(rounded, -0) ? 0 : rounded;
};

function SensorMarker({
  name,
  sensor,
  matrix,
  selected,
  onPick,
  objectRef,
}: {
  name: string;
  sensor: SensorData;
  matrix: THREE.Matrix4;
  selected: boolean;
  onPick: () => void;
  objectRef?: (object: THREE.Object3D | null) => void;
}) {
  const group = useRef<THREE.Group>(null);
  // Set from the spec whenever it changes; the gizmo moves the group in between
  const pose = matrix.elements.join(",");
  useEffect(() => {
    if (!group.current) return;
    matrix.decompose(group.current.position, group.current.quaternion, group.current.scale);
    group.current.updateMatrixWorld();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pose]);
  useEffect(() => {
    objectRef?.(group.current);
    return () => objectRef?.(null);
  }, [objectRef]);

  const color = selected ? "#f08a3c" : "#2f7fd9";
  return (
    <group ref={group}>
      <mesh
        onClick={(e) => {
          e.stopPropagation();
          onPick();
        }}
      >
        {castsRays(sensor) ? <sphereGeometry args={[0.012, 16, 12]} /> : <boxGeometry args={[0.024, 0.024, 0.012]} />}
        <meshStandardMaterial color={color} />
      </mesh>
      <axesHelper args={[0.06]} />
      {castsRays(sensor) && <RayLines sensor={sensor} color={color} />}
      {selected && (
        <Html position={[0, 0, 0.04]} center className="sensor-label">
          {name}
        </Html>
      )}
    </group>
  );
}

/**
 * A raycaster's rays, from Genesis's own pattern so they're exactly where it casts them, with a
 * dot where each meets the ground: what a height scan reads.
 */
function RayLines({ sensor, color }: { sensor: SensorData; color: string }) {
  const pattern = isPlainObject(sensor.options?.pattern) ? sensor.options!.pattern : null;
  const key = JSON.stringify(pattern);
  const [rays, setRays] = useState<Rays | null>(null);
  useEffect(() => {
    if (!pattern) return;
    let current = true;
    const timer = setTimeout(() => {
      api.rays(pattern).then(
        (r) => current && setRays(r),
        () => current && setRays(null),
      );
    }, 300);
    return () => {
      current = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const number = (value: unknown, otherwise: number) =>
    typeof value === "number" && Number.isFinite(value) ? value : otherwise;
  const maxRange = number(sensor.options?.max_range, DEFAULT_MAX_RANGE);
  const minRange = number(sensor.options?.min_range, 0);
  const geometry = useMemo(() => {
    if (!rays) return null;
    const lines = new THREE.BufferGeometry();
    lines.setAttribute("position", new THREE.BufferAttribute(new Float32Array(rays.starts.length * 6), 3));
    const hits = new THREE.BufferGeometry();
    hits.setAttribute("position", new THREE.BufferAttribute(new Float32Array(rays.starts.length * 3), 3));
    return { lines, hits };
  }, [rays]);
  useEffect(
    () => () => {
      geometry?.lines.dispose();
      geometry?.hits.dispose();
    },
    [geometry],
  );

  // Where each ray ends depends on where the sensor is in the world, which the gizmo changes
  // between saves, so it's worked out again whenever that moves. A new pattern has new, empty
  // geometry, which has to be filled in even if the sensor hasn't moved.
  const segments = useRef<THREE.LineSegments>(null);
  const placed = useRef<{ geometry: typeof geometry; at: string } | null>(null);
  useFrame(() => {
    const frame = segments.current?.parent;
    if (!rays || !geometry || !frame) return;
    const at = `${frame.matrixWorld.elements.join(",")} ${minRange} ${maxRange}`;
    const alreadyDrawn = placed.current?.geometry === geometry && placed.current.at === at;
    if (alreadyDrawn) return;
    placed.current = { geometry, at };

    const toWorld = frame.matrixWorld;
    const line = geometry.lines.getAttribute("position") as THREE.BufferAttribute;
    const hit = geometry.hits.getAttribute("position") as THREE.BufferAttribute;
    const start = new THREE.Vector3();
    const dir = new THREE.Vector3();
    const worldStart = new THREE.Vector3();
    const worldDir = new THREE.Vector3();
    let hits = 0;
    rays.starts.forEach((s, i) => {
      start.fromArray(s);
      dir.fromArray(rays.dirs[i]).normalize();
      worldStart.copy(start).applyMatrix4(toWorld);
      worldDir.copy(dir).transformDirection(toWorld);
      // The ground is z = 0, where the view draws it; a ray only meets it going down
      const toGround = worldDir.z < -1e-6 ? -worldStart.z / worldDir.z : Infinity;
      const meets = toGround >= minRange && toGround <= maxRange;
      const end = start.clone().addScaledVector(dir, Math.min(meets ? toGround : maxRange, MAX_RAY_LENGTH));
      line.setXYZ(i * 2, start.x, start.y, start.z);
      line.setXYZ(i * 2 + 1, end.x, end.y, end.z);
      if (meets) {
        const ground = start.addScaledVector(dir, toGround);
        hit.setXYZ(hits++, ground.x, ground.y, ground.z);
      }
    });
    line.needsUpdate = true;
    hit.needsUpdate = true;
    geometry.hits.setDrawRange(0, hits);
    geometry.lines.computeBoundingSphere();
    geometry.hits.computeBoundingSphere();
  });

  if (!geometry) return null;
  return (
    <>
      <lineSegments ref={segments} geometry={geometry.lines} raycast={() => null}>
        {/* Fade the rays as their number grows past CLEAR_RAYS */}
        <lineBasicMaterial
          color={color}
          transparent
          opacity={0.35 * Math.min(1, Math.sqrt(CLEAR_RAYS / rays!.starts.length))}
        />
      </lineSegments>
      <points geometry={geometry.hits} raycast={() => null}>
        <pointsMaterial color={color} size={4} sizeAttenuation={false} />
      </points>
    </>
  );
}
