// The robot in 3D, as Genesis builds it, with the spec's sensors on it
import { Grid, Html, OrbitControls, TransformControls, useGLTF } from "@react-three/drei";
import { Canvas, ThreeEvent, useFrame, useThree } from "@react-three/fiber";
import { CSSProperties, Fragment, MutableRefObject, Suspense, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { api, ObjectData, PreviewStage, Rays, RobotLink, RobotPreview, RobotSite, SensorData } from "./api";
import type { ScenePart } from "./selection";
import { isPlainObject } from "./spec";
import { Stage, StageList } from "./Stages";

// Genesis is z-up
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

// The steps Genesis takes the first time it shows a robot
const PREVIEW_STAGES: Stage[] = [
  { id: "starting", label: "Starting Genesis" },
  {
    id: "building",
    label: "Building the robot",
    hint: "Genesis compiles its simulator the first time, which can take a minute or two.",
  },
  { id: "exporting", label: "Sending it to the 3D view" },
];

/** The sensors offered first when adding a sensor to a link. The inspector's list has the rest. */
export const QUICK_SENSORS = ["IMU", "Raycaster", "Contact"];

const ACCENT_COLOR = "#f08a3c";
const SENSOR_COLOR = "#2f7fd9";
const SITE_COLOR = "#8a5cd6";
const UNUSABLE_SITE_COLOR = "#9b988f";
const FALLBACK_BACKGROUND = "#f0efec";
// Glow added to a link or an object, on top of its own color
const HOVER_GLOW = new THREE.Color(ACCENT_COLOR).multiplyScalar(0.25);
const SELECTED_GLOW = new THREE.Color(ACCENT_COLOR).multiplyScalar(0.55);
const NO_GLOW = new THREE.Color(0, 0, 0);
const XRAY_OPACITY = 0.2;

// Vertical field of view in degrees, when the view isn't looking through the spec's camera
const VIEW_FOV = 40;
// The side the view looks at things from
const VIEW_DIRECTION = new THREE.Vector3(1, -1.2, 0.8).normalize();
// How far the camera stands from what it frames, as a multiple of the framed box's diagonal
const ROBOT_DISTANCE_FACTOR = 1.6;
const OBJECTS_DISTANCE_FACTOR = 1.5;
// The camera follows the robot once its center moves by this fraction of the robot's size
const RECENTER_FRACTION = 0.25;
// Roughly the space a robot takes up, in metres. The robot itself may not be drawn yet.
const TYPICAL_ROBOT_BOUNDS = new THREE.Box3(new THREE.Vector3(-0.4, -0.3, 0), new THREE.Vector3(0.4, 0.3, 0.5));

// What the server uses for an object's settings that the spec leaves out, in metres. Matches the
// defaults of ObjectSpec in genesis_forge/spec/schema.py.
const DEFAULT_OBJECT_SIZE = [0.1, 0.1, 0.1];
const DEFAULT_OBJECT_RADIUS = 0.05;
const DEFAULT_OBJECT_HEIGHT = 0.1;
const DEFAULT_OBJECT_X = 1;
// The gap between two objects in a row
const OBJECT_GAP = 0.4;
// Genesis's own gray, as RGBA
const DEFAULT_OBJECT_COLOR = [0.6, 0.6, 0.6, 1];

// The longest a ray is drawn, in metres, so a 20 m lidar doesn't dwarf the robot. A dot still shows
// where a longer ray meets the ground.
const MAX_RAY_LENGTH = 1.0;
const RAY_OPACITY = 0.35;
// With more rays than this, each ray is drawn fainter, so thousands of rays don't hide the robot
const CLEAR_RAYS = 400;
// The range Genesis uses when a sensor doesn't set max_range, in metres
const DEFAULT_MAX_RANGE = 20;
// How long to wait after a change to a pattern before asking Genesis for its rays
const RAYS_DEBOUNCE_MS = 300;
// A ray whose downward slope is smaller than this counts as level, and never meets the ground
const LEVEL_SLOPE = 1e-6;
const COORDINATES_PER_POINT = 3;
const POINTS_PER_LINE = 2;

const RADIANS_PER_DEGREE = Math.PI / 180;
// Genesis turns a sensor's euler_offset into a rotation as roll, then pitch, then yaw
const EULER_ORDER = "ZYX";
// Decimal places a dragged sensor's offsets keep: metres to a tenth of a millimetre, and degrees
const OFFSET_PLACES = 4;
const ANGLE_PLACES = 2;

// How far each link is indented in the list of links, by its depth in the tree
const LINK_INDENT_PX = 10;
const LINK_INDENT_PER_LEVEL_PX = 14;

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
  /** Look from where the spec's camera is, and frame what that camera records */
  lookThrough: (camera: CameraPlacement) => void;
  /** Where the view is looking from and at, now */
  current: () => { pos: number[]; lookat: number[] };
}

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

type GizmoMode = "translate" | "rotate";

/** The shape of a camera's picture, as width over height, and its vertical field of view in degrees. */
interface Framing {
  aspect: number;
  fov: number;
}

/**
 * True once something other than the robot has aimed the view's camera: an object that was
 * picked, or the spec's camera. A robot that finishes loading after that leaves the view alone.
 */
type CameraPlaced = MutableRefObject<boolean>;

/** The parts of drei's OrbitControls used here. Fiber's own type for `controls` leaves them out. */
interface ViewControls extends THREE.EventDispatcher<{ start: object }> {
  /** The point the camera looks at and turns around */
  target: THREE.Vector3;
  update: () => void;
}

interface RobotViewProps {
  preview: RobotPreview | null;
  loading: boolean;
  /** What Genesis is doing while the robot loads */
  stage: PreviewStage | null;
  error: string | null;
  sensors: Record<string, SensorData>;
  /** Groups of objects in the scene, drawn where they start */
  objects: Record<string, ObjectData>;
  selection: Selection;
  onSelect: (selection: Selection) => void;
  /** A sensor was dragged to a new offset from its link: metres, and xyz degrees */
  onMoveSensor: (name: string, pos: number[], euler: number[]) => void;
  onAddSensor: (mount: Mount, type: string) => void;
  /** Links to tint, like the ones a contact manager watches */
  highlight: string[];
  /** Filled in with what can be done with the view's camera */
  viewRef: MutableRefObject<ViewHandle | null>;
}

export function RobotView({
  preview,
  loading,
  stage,
  error,
  sensors,
  objects,
  selection,
  onSelect,
  onMoveSensor,
  onAddSensor,
  highlight,
  viewRef,
}: RobotViewProps) {
  const [mode, setMode] = useState<GizmoMode>("translate");
  const cameraPlaced = useRef(false);
  const [showLinks, setShowLinks] = useState(false);
  // Hiding links and X-ray only change the view, to reach sensors behind a panel. The spec doesn't save them.
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [xray, setXray] = useState(false);
  // Set while the view looks through the spec's camera
  const [framing, setFraming] = useState<Framing | null>(null);
  // Stop looking through the spec's camera when its settings close
  const cameraSelected = selection?.kind === "scene" && selection.part === "camera";
  useEffect(() => {
    if (!cameraSelected) setFraming(null);
  }, [cameraSelected]);

  const selectedLink = selection?.kind === "link" ? selection.name : null;
  const selectedSite =
    selection?.kind === "site" ? preview?.sites.find((site) => site.name === selection.name) : undefined;
  const selectedSensor = selection?.kind === "sensor" ? selection.name : null;
  const selectedObject = selection?.kind === "object" ? selection.name : null;
  // A sensor on a site stays where the site is, so it can't be dragged
  const canDragSensor = selectedSensor !== null && !sensors[selectedSensor]?.site;

  const toggleHidden = (link: string) => {
    const next = new Set(hidden);
    const wasHidden = next.delete(link);
    if (!wasHidden) next.add(link);
    setHidden(next);
  };

  // A click on empty space clears the selection only when a link is selected
  const clearSelectedLink = (event: MouseEvent) => {
    if (event.type === "click" && selectedLink !== null) onSelect(null);
  };

  return (
    <div className="viewer">
      <Canvas
        camera={{ position: [1.1, -1.3, 0.9], fov: VIEW_FOV, near: 0.01, far: 100 }}
        dpr={[1, 2]}
        onPointerMissed={clearSelectedLink}
      >
        <color attach="background" args={[backgroundColor()]} />
        <hemisphereLight args={["#ffffff", "#8a877f", 1.4]} />
        <directionalLight position={[2, -3, 5]} intensity={1.6} />
        {/* Turned to lie on the ground, since the grid is drawn y-up */}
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
              preview={preview}
              selectedLink={selectedLink ?? selectedSite?.link ?? null}
              highlight={highlight}
              onSelect={onSelect}
              hidden={hidden}
              xray={xray}
              cameraPlaced={cameraPlaced}
            />
            <Sites preview={preview} selected={selectedSite?.name ?? null} onSelect={onSelect} />
            <Sensors
              preview={preview}
              sensors={sensors}
              selectedSensor={selectedSensor}
              canDrag={canDragSensor}
              mode={mode}
              onSelect={onSelect}
              onMoveSensor={onMoveSensor}
            />
          </Suspense>
        )}
        <Objects cameraPlaced={cameraPlaced} objects={objects} selected={selectedObject} onSelect={onSelect} />
        <OrbitControls makeDefault />
        <CameraRig cameraPlaced={cameraPlaced} viewRef={viewRef} framing={framing} onFrame={setFraming} />
      </Canvas>
      {framing && (
        <div className="camera-frame" style={{ "--aspect": framing.aspect } as CSSProperties}>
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
        {canDragSensor && (
          <div className="segmented" role="group" aria-label="Gizmo">
            <button
              className={mode === "translate" ? "on" : ""}
              aria-pressed={mode === "translate"}
              onClick={() => setMode("translate")}
            >
              Move
            </button>
            <button
              className={mode === "rotate" ? "on" : ""}
              aria-pressed={mode === "rotate"}
              onClick={() => setMode("rotate")}
            >
              Rotate
            </button>
          </div>
        )}
        {selectedLink && (
          <AddSensorButtons
            name={selectedLink}
            label={`Add a sensor to ${selectedLink}`}
            onAdd={(type) => onAddSensor({ link: selectedLink }, type)}
          />
        )}
        {selectedSite && !selectedSite.problem && (
          <AddSensorButtons
            name={selectedSite.name}
            label={`Add a sensor to the site ${selectedSite.name}`}
            onAdd={(type) => onAddSensor({ site: selectedSite.name }, type)}
          />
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
              aria-pressed={xray}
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
          <button className="panel-title as-button" aria-expanded={showLinks} onClick={() => setShowLinks(!showLinks)}>
            <span>
              {preview.links.length} links · {preview.n_dofs} dofs
              {preview.sites.length > 0 && ` · ${preview.sites.length} site${preview.sites.length === 1 ? "" : "s"}`}
            </span>
            <span className="muted">{showLinks ? "Hide" : "Show"}</span>
          </button>
          {showLinks && (
            <LinkTree
              preview={preview}
              selectedLink={selectedLink}
              selectedSite={selectedSite?.name ?? null}
              hidden={hidden}
              highlight={highlight}
              onSelect={onSelect}
              onToggleHidden={toggleHidden}
            />
          )}
        </div>
      )}

      {(loading || error || !preview) && <LoadingOverlay error={error} stage={stage} />}
    </div>
  );
}

/** The page's background color, so the 3D view follows the light or dark theme. */
function backgroundColor(): string {
  const pageStyle = getComputedStyle(document.documentElement);
  return pageStyle.getPropertyValue("--surface-2").trim() || FALLBACK_BACKGROUND;
}

interface AddSensorButtonsProps {
  /** The link or site the sensor goes on */
  name: string;
  /** What a screen reader calls the group of buttons */
  label: string;
  onAdd: (type: string) => void;
}

function AddSensorButtons({ name, label, onAdd }: AddSensorButtonsProps) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      <span className="segmented-label">Add to {name}:</span>
      {QUICK_SENSORS.map((type) => (
        <button key={type} onClick={() => onAdd(type)}>
          {type}
        </button>
      ))}
    </div>
  );
}

/** Covers the view while the robot loads, or when Genesis couldn't build it. */
function LoadingOverlay({ error, stage }: { error: string | null; stage: PreviewStage | null }) {
  if (error) {
    return (
      <div className="viewer-overlay error">
        <strong>Genesis couldn't build the robot</strong>
        <span className="mono">{error}</span>
      </div>
    );
  }
  return (
    <div className="viewer-overlay">
      {stage?.stage ? (
        <StageList stages={PREVIEW_STAGES} current={stage.stage} since={stage.stage_at} />
      ) : (
        <span>Loading the robot…</span>
      )}
    </div>
  );
}

interface LinkTreeProps {
  preview: RobotPreview;
  selectedLink: string | null;
  selectedSite: string | null;
  hidden: Set<string>;
  highlight: string[];
  onSelect: (selection: Selection) => void;
  onToggleHidden: (link: string) => void;
}

/** The robot's links as an indented list, each followed by the sites on it. */
function LinkTree({ preview, selectedLink, selectedSite, hidden, highlight, onSelect, onToggleHidden }: LinkTreeProps) {
  const indent = (depth: number) => ({ paddingLeft: LINK_INDENT_PX + depth * LINK_INDENT_PER_LEVEL_PX });
  return (
    <ul className="link-tree">
      {linksInTreeOrder(preview.links).map(({ link, depth }) => {
        const isSelected = link.name === selectedLink;
        const isHidden = hidden.has(link.name);
        const sites = preview.sites.filter((site) => site.link === link.name);
        return (
          <Fragment key={link.name}>
            <li className={isHidden ? "hidden-link" : ""}>
              <button
                className={isSelected ? "selected" : ""}
                aria-current={isSelected}
                style={indent(depth)}
                onClick={() => onSelect({ kind: "link", name: link.name })}
              >
                {link.name}
                {highlight.includes(link.name) && (
                  <span
                    className="dot status-running"
                    role="img"
                    aria-label="Matched by what you're editing, or watched for contact"
                    title="Matched by what you're editing, or watched for contact"
                  />
                )}
              </button>
              <button
                className="link-visibility"
                aria-label={`${isHidden ? "Show" : "Hide"} ${link.name}`}
                onClick={() => onToggleHidden(link.name)}
              >
                {isHidden ? "show" : "hide"}
              </button>
            </li>
            {sites.map((site) => (
              <li key={site.name}>
                <button
                  className={site.name === selectedSite ? "selected" : ""}
                  aria-current={site.name === selectedSite}
                  style={indent(depth + 1)}
                  onClick={() => onSelect({ kind: "site", name: site.name })}
                >
                  ◆ {site.name}
                </button>
              </li>
            ))}
          </Fragment>
        );
      })}
    </ul>
  );
}

/** The links in tree order, each with its depth. */
function linksInTreeOrder(links: RobotLink[]): { link: RobotLink; depth: number }[] {
  const ordered: { link: RobotLink; depth: number }[] = [];
  const addChildren = (parentIndex: number, depth: number) => {
    const children = links.filter((link) => link.parent === parentIndex);
    for (const link of children) {
      ordered.push({ link, depth });
      addChildren(link.index, depth + 1);
    }
  };
  // The root link's parent is -1
  addChildren(-1, 0);
  return ordered;
}

/** An object's sizes in metres, with the server's defaults for those the spec leaves out. */
function objectSizes(object: ObjectData) {
  const { size = DEFAULT_OBJECT_SIZE, radius = DEFAULT_OBJECT_RADIUS, height = DEFAULT_OBJECT_HEIGHT } = object;
  return { size, radius, height };
}

/** The z that rests an object on the ground. */
function restingHeight(object: ObjectData): number {
  const { size, radius, height } = objectSizes(object);
  if (object.shape === "Box") return size[2] / 2;
  if (object.shape === "Cylinder") return height / 2;
  return radius;
}

/** Where each object of a group starts, before an event moves it. Matches the server's ObjectSpec.start. */
function objectStarts(object: ObjectData): [number, number, number][] {
  const { size, radius } = objectSizes(object);
  const [x, y, z] = object.pos ?? [DEFAULT_OBJECT_X, 0, restingHeight(object)];
  const footprint = object.shape === "Box" ? size[0] : 2 * radius;
  const spacing = footprint + OBJECT_GAP;
  const count = Math.max(1, object.count ?? 1);
  return Array.from({ length: count }, (_, index) => [x + index * spacing, y, z]);
}

interface ObjectsProps {
  cameraPlaced: CameraPlaced;
  objects: Record<string, ObjectData>;
  selected: string | null;
  onSelect: (selection: Selection) => void;
}

/** The scene's groups of objects, like obstacles, where they start. */
function Objects({ objects, selected, onSelect, cameraPlaced }: ObjectsProps) {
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
    frameBox(box, camera, controls as unknown as ViewControls, OBJECTS_DISTANCE_FACTOR);
    cameraPlaced.current = true;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected, controls]);

  return (
    <>
      {Object.entries(objects).map(([name, object]) => (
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

interface ObjectMeshProps {
  object: ObjectData;
  /** The object's place in its group, which picks its color */
  index: number;
  position: [number, number, number];
  isSelected: boolean;
  onPick: () => void;
}

/** One object of a group. */
function ObjectMesh({ object, index, position, isSelected, onPick }: ObjectMeshProps) {
  const { shape, colors = [] } = object;
  const { size, radius, height } = objectSizes(object);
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

/** A pose as a matrix, from a position and Genesis's w, x, y, z quaternion. */
function poseMatrix(pos: [number, number, number], quat: [number, number, number, number]): THREE.Matrix4 {
  const [w, x, y, z] = quat;
  return new THREE.Matrix4().compose(
    new THREE.Vector3(...pos),
    new THREE.Quaternion(x, y, z, w),
    new THREE.Vector3(1, 1, 1),
  );
}

/** Where a link is in the world. */
const linkMatrix = (link: RobotLink) => poseMatrix(link.pos, link.quat);

/** Where a sensor is in the world, at its offset from its link. */
function sensorMatrix(link: RobotLink, sensor: SensorData): THREE.Matrix4 {
  const [x, y, z] = sensor.pos_offset ?? [0, 0, 0];
  const [roll, pitch, yaw] = sensor.euler_offset ?? [0, 0, 0];
  const euler = new THREE.Euler(
    roll * RADIANS_PER_DEGREE,
    pitch * RADIANS_PER_DEGREE,
    yaw * RADIANS_PER_DEGREE,
    EULER_ORDER,
  );
  const offset = new THREE.Matrix4().compose(
    new THREE.Vector3(x, y, z),
    new THREE.Quaternion().setFromEuler(euler),
    new THREE.Vector3(1, 1, 1),
  );
  return linkMatrix(link).multiply(offset);
}

/** Where a site is in the world, or null if the robot doesn't have the site's link. */
function siteMatrix(links: Map<string, RobotLink>, site: RobotSite): THREE.Matrix4 | null {
  const link = links.get(site.link ?? "");
  if (!link) return null;
  return linkMatrix(link).multiply(poseMatrix(site.pos, site.quat));
}

/** A number rounded to some decimal places, with 0 in place of -0. */
function round(value: number, places: number): number {
  const rounded = Number(value.toFixed(places));
  return rounded === 0 ? 0 : rounded;
}

/** A position and a rotation as a sensor's offsets: metres, and roll, pitch and yaw in degrees. */
function toOffsets(pos: number[], quaternion: THREE.Quaternion): { pos_offset: number[]; euler_offset: number[] } {
  const euler = new THREE.Euler().setFromQuaternion(quaternion, EULER_ORDER);
  const angles = [euler.x, euler.y, euler.z];
  return {
    pos_offset: pos.map((metres) => round(metres, OFFSET_PLACES)),
    euler_offset: angles.map((radians) => round(radians / RADIANS_PER_DEGREE, ANGLE_PLACES)),
  };
}

/** A site's pose on its link as a sensor's offsets. */
export function siteOffsets(site: RobotSite): { pos_offset: number[]; euler_offset: number[] } {
  const [w, x, y, z] = site.quat;
  return toOffsets(site.pos, new THREE.Quaternion(x, y, z, w));
}

interface RobotProps {
  preview: RobotPreview;
  selectedLink: string | null;
  highlight: string[];
  onSelect: (selection: Selection) => void;
  hidden: Set<string>;
  xray: boolean;
  cameraPlaced: CameraPlaced;
}

/** The robot's meshes, posed, tinted and clickable by link. */
function Robot({ preview, selectedLink, highlight, onSelect, hidden, xray, cameraPlaced }: RobotProps) {
  const glbUrl = api.robotGlbUrl(preview.key);
  const gltf = useGLTF(glbUrl);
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

/** Stands in for an object's raycast, so the pointer passes through the object. */
const ignorePointer = () => {};

/** Move the camera to show a whole box, from the view's usual side. */
function frameBox(box: THREE.Box3, camera: THREE.Camera, controls: ViewControls, distanceFactor: number) {
  const center = box.getCenter(new THREE.Vector3());
  const diagonal = box.getSize(new THREE.Vector3()).length();
  controls.target.copy(center);
  camera.position.copy(center).addScaledVector(VIEW_DIRECTION, diagonal * distanceFactor);
  controls.update();
}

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
function CameraRig({ viewRef, framing, onFrame, cameraPlaced }: CameraRigProps) {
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

/** The vertical field of view, in degrees, that shows a camera's whole picture in a view of this aspect ratio. */
function fovToShow(framing: Framing, viewAspect: number): number {
  const widening = Math.max(1, framing.aspect / viewAspect);
  const halfAngle = (framing.fov / 2) * RADIANS_PER_DEGREE;
  const widenedHalfAngle = Math.atan(Math.tan(halfAngle) * widening);
  return (2 * widenedHalfAngle) / RADIANS_PER_DEGREE;
}

/**
 * Point the camera at a robot, from far enough to see all of it. The robot is shown before Genesis
 * has posed it, so the camera follows each new pose until someone moves the camera by hand.
 */
function useFitCamera(robot: THREE.Object3D, key: string, links: RobotLink[], cameraPlaced: CameraPlaced) {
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
    frameBox(box, camera, orbit, ROBOT_DISTANCE_FACTOR);
  }, [robot, key, links, camera, orbit, cameraPlaced]);
}

interface SensorsProps {
  preview: RobotPreview;
  sensors: Record<string, SensorData>;
  selectedSensor: string | null;
  /** Whether the selected sensor can be dragged */
  canDrag: boolean;
  mode: GizmoMode;
  onSelect: (selection: Selection) => void;
  onMoveSensor: RobotViewProps["onMoveSensor"];
}

/** A marker for each sensor, and the gizmo that drags the selected one. */
function Sensors({ preview, sensors, selectedSensor, canDrag, mode, onSelect, onMoveSensor }: SensorsProps) {
  const links = useMemo(() => new Map(preview.links.map((link) => [link.name, link])), [preview]);
  const sites = useMemo(() => new Map(preview.sites.map((site) => [site.name, site])), [preview]);
  const [selectedObject, setSelectedObject] = useState<THREE.Object3D | null>(null);

  // Genesis puts a sensor without a link on the first link
  const linkFor = (sensor: SensorData | undefined) => links.get(sensor?.link ?? "") ?? preview.links[0];

  /** Where a sensor is: on its site, or at its offset from its link. Null if the robot doesn't have the site. */
  const matrixOf = (sensor: SensorData) => {
    if (!sensor.site) return sensorMatrix(linkFor(sensor), sensor);
    const site = sites.get(sensor.site);
    return site ? siteMatrix(links, site) : null;
  };

  const finishMove = () => {
    if (!selectedObject || !selectedSensor) return;
    const link = linkFor(sensors[selectedSensor]);
    // The spec keeps a sensor's pose relative to its link
    const offset = linkMatrix(link).invert().multiply(selectedObject.matrixWorld);
    const position = new THREE.Vector3();
    const quaternion = new THREE.Quaternion();
    offset.decompose(position, quaternion, new THREE.Vector3());
    const { pos_offset, euler_offset } = toOffsets(position.toArray(), quaternion);
    onMoveSensor(selectedSensor, pos_offset, euler_offset);
  };

  return (
    <>
      {Object.entries(sensors).map(([name, sensor]) => {
        const matrix = matrixOf(sensor);
        if (!matrix) return null;
        const isSelected = name === selectedSensor;
        return (
          <SensorMarker
            key={name}
            name={name}
            sensor={sensor}
            matrix={matrix}
            isSelected={isSelected}
            onPick={() => onSelect({ kind: "sensor", name })}
            objectRef={isSelected ? setSelectedObject : undefined}
          />
        );
      })}
      {canDrag && selectedSensor && selectedObject && sensors[selectedSensor] && (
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

interface SitesProps {
  preview: RobotPreview;
  selected: string | null;
  onSelect: (selection: Selection) => void;
}

/** The robot's MJCF sites, as small diamonds. Clicking a site offers to put a sensor on it. */
function Sites({ preview, selected, onSelect }: SitesProps) {
  const links = useMemo(() => new Map(preview.links.map((link) => [link.name, link])), [preview]);
  const [hovered, setHovered] = useState<string | null>(null);
  return (
    <>
      {preview.sites.map((site) => {
        const matrix = siteMatrix(links, site);
        if (!matrix) return null;
        const position = new THREE.Vector3().setFromMatrixPosition(matrix);
        const isSelected = site.name === selected;
        return (
          <group key={site.name} position={position}>
            <mesh
              onClick={(event) => {
                event.stopPropagation();
                onSelect({ kind: "site", name: site.name });
              }}
              onPointerOver={(event) => {
                event.stopPropagation();
                setHovered(site.name);
              }}
              onPointerOut={() => setHovered(null)}
            >
              <octahedronGeometry args={[isSelected ? 0.011 : 0.008]} />
              <meshStandardMaterial color={siteColor(site, isSelected)} />
            </mesh>
            {(isSelected || hovered === site.name) && (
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

/** A site's color. A site that can't take a sensor is gray. */
function siteColor(site: RobotSite, isSelected: boolean): string {
  if (isSelected) return ACCENT_COLOR;
  return site.problem ? UNUSABLE_SITE_COLOR : SITE_COLOR;
}

// The parts of three.js's TransformControls that keepArrowsOnTheirAxes changes, which its types leave out
type GizmoHandle = THREE.Object3D & { tag?: string };
type GizmoGroups = Record<string, THREE.Object3D>;
type Gizmo = THREE.Object3D & { mode: string; picker: GizmoGroups; gizmo: GizmoGroups };

const patchedGizmos = new WeakSet<THREE.Object3D>();
// A handle scaled below this is one three.js has hidden
const HIDDEN_HANDLE_SCALE = 1e-9;

/**
 * Keep the gizmo's move arrows on the positive ends of their axes.
 *
 * three.js turns each arrow to whichever end of its axis faces the camera, so an arrow can point the
 * opposite way to the sensor's frame line for that axis.
 */
function keepArrowsOnTheirAxes(controls: unknown) {
  const gizmo = (controls as { gizmo?: Gizmo } | null)?.gizmo;
  if (!gizmo) return;
  const alreadyPatched = patchedGizmos.has(gizmo);
  if (alreadyPatched) return;
  patchedGizmos.add(gizmo);

  const updateMatrixWorld = gizmo.updateMatrixWorld;
  gizmo.updateMatrixWorld = (force?: boolean) => {
    updateMatrixWorld(force);
    if (gizmo.mode !== "translate") return;
    const handles: GizmoHandle[] = [...gizmo.picker.translate.children, ...gizmo.gizmo.translate.children];
    for (const handle of handles) {
      const { scale } = handle;
      // three.js shrinks an axis that points straight at the camera to nothing. Leave that axis hidden.
      const isHidden = Math.abs(scale.x) < HIDDEN_HANDLE_SCALE;
      if (isHidden) continue;
      // Each axis has an arrow for its positive end, "fwd", and one for its negative end, "bwd"
      if (handle.tag === "fwd") handle.visible = true;
      if (handle.tag === "bwd") handle.visible = false;
      scale.set(Math.abs(scale.x), Math.abs(scale.y), Math.abs(scale.z));
      handle.updateMatrixWorld(true);
    }
  };
}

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
function SensorMarker({ name, sensor, matrix, isSelected, onPick, objectRef }: SensorMarkerProps) {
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

/** The rays of a pattern, from Genesis. Null until they arrive, or if Genesis can't make them. */
function useRays(pattern: Record<string, unknown>): Rays | null {
  const [rays, setRays] = useState<Rays | null>(null);
  // Every spec edit makes a new pattern object, so compare patterns as JSON
  const patternJson = JSON.stringify(pattern);
  useEffect(() => {
    let isCurrent = true;
    const show = (next: Rays | null) => {
      if (isCurrent) setRays(next);
    };
    const timer = setTimeout(() => {
      api.rays(pattern).then(show, () => show(null));
    }, RAYS_DEBOUNCE_MS);
    return () => {
      isCurrent = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [patternJson]);
  return rays;
}

/** An empty geometry with room for some points. */
function pointsGeometry(pointCount: number): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  const coordinates = new Float32Array(pointCount * COORDINATES_PER_POINT);
  geometry.setAttribute("position", new THREE.BufferAttribute(coordinates, COORDINATES_PER_POINT));
  return geometry;
}

/** A line for each ray, and a dot for each ray that meets the ground. */
interface RayGeometry {
  lines: THREE.BufferGeometry;
  hits: THREE.BufferGeometry;
}

/** Work out where each ray ends and meets the ground, for a sensor placed at `toWorld`. */
function drawRays(rays: Rays, geometry: RayGeometry, toWorld: THREE.Matrix4, minRange: number, maxRange: number) {
  const linePoints = geometry.lines.getAttribute("position") as THREE.BufferAttribute;
  const hitPoints = geometry.hits.getAttribute("position") as THREE.BufferAttribute;
  const start = new THREE.Vector3();
  const direction = new THREE.Vector3();
  const end = new THREE.Vector3();
  const ground = new THREE.Vector3();
  const worldStart = new THREE.Vector3();
  const worldDirection = new THREE.Vector3();
  let hitCount = 0;

  rays.starts.forEach((rayStart, index) => {
    start.fromArray(rayStart);
    direction.fromArray(rays.dirs[index]).normalize();
    worldStart.copy(start).applyMatrix4(toWorld);
    worldDirection.copy(direction).transformDirection(toWorld);

    // The ground is z = 0, where the view draws it. Only a ray that points down meets the ground.
    const pointsDown = worldDirection.z < -LEVEL_SLOPE;
    const distanceToGround = pointsDown ? -worldStart.z / worldDirection.z : Infinity;
    const meetsGround = distanceToGround >= minRange && distanceToGround <= maxRange;

    const rayLength = meetsGround ? distanceToGround : maxRange;
    end.copy(start).addScaledVector(direction, Math.min(rayLength, MAX_RAY_LENGTH));
    const firstPoint = index * POINTS_PER_LINE;
    linePoints.setXYZ(firstPoint, start.x, start.y, start.z);
    linePoints.setXYZ(firstPoint + 1, end.x, end.y, end.z);

    if (meetsGround) {
      ground.copy(start).addScaledVector(direction, distanceToGround);
      hitPoints.setXYZ(hitCount, ground.x, ground.y, ground.z);
      hitCount += 1;
    }
  });

  linePoints.needsUpdate = true;
  hitPoints.needsUpdate = true;
  geometry.hits.setDrawRange(0, hitCount);
  geometry.lines.computeBoundingSphere();
  geometry.hits.computeBoundingSphere();
}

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
function RayLines({ pattern, minRange, maxRange, color }: RayLinesProps) {
  const rays = useRays(pattern);
  const geometry = useMemo((): RayGeometry | null => {
    if (!rays) return null;
    const rayCount = rays.starts.length;
    return { lines: pointsGeometry(rayCount * POINTS_PER_LINE), hits: pointsGeometry(rayCount) };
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
