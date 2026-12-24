// Posing the robot's joints, saving the pose as the starting pose, and standing the robot on the ground
import { useContext, useEffect, useMemo, useRef, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { RobotJoint, RobotPose, RobotPreview, SpecData } from "../shared/api";
import {
  actuatorManagers,
  defaultPose,
  groundHeight,
  jointRange,
  movableJoints,
  roundPosition,
  saveDefaultPose,
  setHeight,
} from "./pose";
import { FormContext, pointing } from "../forms/formContext";
import { NumberInput } from "../forms/inputs";
import { exactPattern } from "../shared/spec";
import type { SpecEdit } from "../builder/useSpecHistory";

type RobotSection = SpecData["scene"]["robot"];
type JointPositions = Record<string, number>;

// How many steps a slider has over a joint's range
const SLIDER_STEPS = 500;
// How far the number field's arrows move a joint, in radians or metres
const POSITION_STEP = 0.01;
// The robot counts as on the ground when it's closer than this
const GROUND_TOLERANCE_M = 0.0005;

const heightOf = (robot: RobotSection) => robot.pos?.[2] ?? 0;

/** The joint positions shown, what changes them, and what Genesis measured of that pose. */
export interface Posing {
  joints: JointPositions | null;
  setJoint: (name: string, value: number) => void;
  /** Set every joint back to the spec's default_pos */
  loadDefaults: () => void;
  /**
   * The z of the robot's lowest point where the spec places it now. Null if it has no collision
   * shapes, and undefined until Genesis has measured this robot.
   */
  lowest: number | null | undefined;
  error: string | null;
  /** Stand a robot that was just picked on the ground, once Genesis has measured it */
  placeOnGround: () => void;
}

/** A joint's position, as a slider over the joint's range and as a number. */
export function JointSlider({ joint, posing }: { joint: RobotJoint; posing: Posing }) {
  const [low, high] = jointRange(joint);
  const value = posing.joints?.[joint.name] ?? 0;
  const unit = joint.type === "prismatic" ? "m" : "rad";
  const { pointAt } = useContext(FormContext);
  return (
    <div className="joint-slider" {...pointing(pointAt, { kind: "joint", patterns: [exactPattern(joint.name)] })}>
      <div className="joint-name mono" title={`${joint.name}: ${low.toFixed(2)} to ${high.toFixed(2)} ${unit}`}>
        {joint.name}
      </div>
      <input
        type="range"
        min={low}
        max={high}
        step={(high - low) / SLIDER_STEPS}
        value={value}
        aria-label={joint.name}
        onChange={(event) => posing.setJoint(joint.name, Number(event.target.value))}
      />
      <NumberInput
        value={roundPosition(value)}
        step={POSITION_STEP}
        label={joint.name}
        onChange={(position) => posing.setJoint(joint.name, position)}
      />
    </div>
  );
}

interface PosePanelProps {
  spec: SpecData;
  preview: RobotPreview;
  posing: Posing;
  edit: SpecEdit;
}

export function PosePanel({ spec, preview, posing, edit }: PosePanelProps) {
  const joints = movableJoints(preview);
  const managers = actuatorManagers(spec, joints);
  const { joints: shownPose } = posing;

  return (
    <>
      <p className="doc">
        Genesis poses it, so it's what training builds. Saving writes an ActuatorManager's{" "}
        <span className="mono">default_pos</span>, which every reset puts the joints back to.
      </p>
      {joints.length ? (
        <div className="joint-sliders">
          {joints.map((joint) => (
            <JointSlider key={joint.name} joint={joint} posing={posing} />
          ))}
        </div>
      ) : (
        <p className="muted">This robot has no joints to move.</p>
      )}
      {posing.error && <p className="bad small">Genesis couldn't pose it: {posing.error}</p>}
      <div className="row-actions">
        <button
          className="button secondary"
          onClick={posing.loadDefaults}
          title="Every joint back to the spec's default_pos"
        >
          Load default_pos
        </button>
        {managers.map((actuators) => (
          <button
            key={actuators.id}
            className="button secondary"
            disabled={!shownPose || !!actuators.unreadable || !actuators.joints.length}
            title={actuators.unreadable ?? `Write this pose into ${actuators.id}'s default_pos`}
            onClick={() => shownPose && edit((draft) => saveDefaultPose(draft, actuators, shownPose))}
          >
            Save to {actuators.id}
          </button>
        ))}
      </div>
      {!managers.length && joints.length > 0 && (
        <p className="muted small">Add an ActuatorManager to save a pose: its default_pos is where the joints start.</p>
      )}

      <PlaceOnGround currentZ={heightOf(spec.scene.robot)} lowest={posing.lowest} edit={edit} />
    </>
  );
}

interface PlaceOnGroundProps {
  /** The height the spec places the robot at */
  currentZ: number;
  lowest: Posing["lowest"];
  edit: SpecEdit;
}

/** How far the robot is from the ground, and a button that stands the robot on it. */
function PlaceOnGround({ currentZ, lowest, edit }: PlaceOnGroundProps) {
  if (lowest === null || lowest === undefined) {
    return (
      <>
        <h4>Height</h4>
        <p className="muted small">
          {lowest === null ? "The robot has no collision shapes to stand on." : "Measuring the robot…"}
        </p>
      </>
    );
  }

  const targetZ = groundHeight(currentZ, lowest);
  const aboveGround = currentZ - targetZ;
  const isOnGround = Math.abs(aboveGround) < GROUND_TOLERANCE_M;
  const didefaultPoseJson = Math.abs(aboveGround).toFixed(3);
  const direction = aboveGround > 0 ? "above" : "into";

  return (
    <>
      <h4>Height</h4>
      <p className="doc">
        Posed like this, the robot's lowest point is at z = <span className="mono">{lowest.toFixed(4)}</span>, so it
        stands on the ground at z = <span className="mono">{targetZ.toFixed(3)}</span>
        {!isOnGround && ` (${didefaultPoseJson} m ${direction} the ground at its current height)`}. This uses the
        collision shapes, which are what touch the ground.
      </p>
      <div className="row-actions">
        <button
          className="button secondary"
          disabled={isOnGround}
          onClick={() => edit((draft) => setHeight(draft, targetZ))}
        >
          Place on ground
        </button>
      </div>
      <p className="muted small">
        Sets <span className="mono">scene.robot.pos</span>, which a reset puts it back to.
      </p>
    </>
  );
}

/**
 * The z of the robot's lowest point where the spec places the robot now. Genesis takes a moment to
 * measure a robot again after it moves, so this adds how far the robot has moved since then.
 *
 * Returns undefined when the measurement is of another robot, or of this robot turned another way.
 */
function lowestNow(robot: RobotSection, measuredRobot: string, lowest: number | null): number | null | undefined {
  const measured = JSON.parse(measuredRobot) as RobotSection;
  const withoutPos = (section: RobotSection) => JSON.stringify({ ...section, pos: undefined });
  const isSameRobot = withoutPos(robot) === withoutPos(measured);
  if (!isSameRobot) return undefined;
  if (lowest === null) return null;
  return lowest + heightOf(robot) - heightOf(measured);
}

/**
 * State for posing the robot. `posing` holds the joint positions and what changes them. `posed` is
 * the preview with each link where Genesis posed it, for the 3D view and the inspector.
 */
export function usePosing(
  experimentId: string,
  spec: SpecData | null,
  preview: RobotPreview | null,
  ready: boolean,
  edit: SpecEdit,
) {
  const [joints, setJoints] = useState<JointPositions | null>(null);

  // Show the robot in the spec's default_pos, and again whenever default_pos changes. The pose is
  // compared as JSON, so other edits to the spec don't reset joints you're posing.
  const defaultPoseJson = useMemo(
    () => (spec && preview ? JSON.stringify(defaultPose(spec, movableJoints(preview))) : null),
    [spec, preview],
  );
  useEffect(() => {
    if (defaultPoseJson) setJoints(JSON.parse(defaultPoseJson));
  }, [defaultPoseJson]);

  const { pose, measured, error } = usePose(experimentId, spec?.scene.robot, joints, ready);

  // Set when a robot is picked, to put it on the ground once Genesis has measured it. `oldPreview`
  // is the preview of the robot before, which tells when the new robot's preview has arrived.
  const pendingPlacement = useRef<{ oldPreview: RobotPreview | null } | null>(null);
  useEffect(() => {
    if (!pendingPlacement.current || !spec || !pose || !measured) return;
    if (preview === pendingPlacement.current.oldPreview) return;
    // Wait until the measurement is of this robot, in its default pose
    const isDefaultPose = JSON.stringify(measured.joints) === defaultPoseJson;
    const isThisRobot = measured.robot === JSON.stringify(spec.scene.robot);
    if (!isDefaultPose || !isThisRobot) return;
    pendingPlacement.current = null;
    const { lowest } = pose;
    if (lowest === null) return;
    const targetZ = groundHeight(heightOf(spec.scene.robot), lowest);
    edit((draft) => setHeight(draft, targetZ));
  }, [spec, preview, defaultPoseJson, pose, measured, edit]);

  const posed = useMemo((): RobotPreview | null => {
    if (!preview || !pose) return preview;
    const posedLinks = new Map(pose.links.map((link) => [link.name, link]));
    const links = preview.links.map((link) => {
      const posedLink = posedLinks.get(link.name);
      return posedLink ? { ...link, pos: posedLink.pos, quat: posedLink.quat } : link;
    });
    return { ...preview, links };
  }, [preview, pose]);

  const posing: Posing = {
    joints,
    setJoint: (name, value) => setJoints((current) => ({ ...(current ?? {}), [name]: value })),
    loadDefaults: () => {
      if (!spec || !preview) return;
      setJoints(defaultPose(spec, movableJoints(preview)));
    },
    lowest: spec && pose && measured ? lowestNow(spec.scene.robot, measured.robot, pose.lowest) : undefined,
    error,
    placeOnGround: () => {
      pendingPlacement.current = { oldPreview: preview };
    },
  };
  return { posing, posed };
}

/** What to ask Genesis to pose: the spec's robot section, and the joint positions. */
interface PoseRequest {
  robot: unknown;
  joints: JointPositions;
}

/**
 * Genesis's pose of the robot with these joint positions, placed where the spec says.
 *
 * One request is sent at a time. When a request finishes, only the newest change since then is
 * sent, so dragging a slider doesn't queue up old poses.
 */
function usePose(experimentId: string, robot: RobotSection | undefined, joints: JointPositions | null, ready: boolean) {
  const [pose, setPose] = useState<RobotPose | null>(null);
  // What the pose shown was measured for: the robot section, as JSON, and the joints
  const [measured, setMeasured] = useState<{ robot: string; joints: JointPositions } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const busy = useRef(false);
  const waiting = useRef<PoseRequest | null>(null);

  // Compare the robot section as JSON, because every spec edit makes a new object
  const robotJson = JSON.stringify(robot ?? null);
  const request = useMemo(
    (): PoseRequest | null => (ready && robot && joints ? { robot: JSON.parse(robotJson), joints } : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [ready, robotJson, joints],
  );

  useEffect(() => {
    if (!request) return;
    const send = async (next: PoseRequest) => {
      busy.current = true;
      try {
        const newPose = await api.pose(experimentId, next.robot, next.joints);
        setPose(newPose);
        setMeasured({ robot: JSON.stringify(next.robot), joints: next.joints });
        setError(null);
      } catch (caught) {
        setError(errorMessage(caught));
      } finally {
        busy.current = false;
        const newest = waiting.current;
        waiting.current = null;
        if (newest) send(newest);
      }
    };
    if (busy.current) waiting.current = request;
    else send(request);
  }, [request, experimentId]);

  return { pose, measured, error };
}
