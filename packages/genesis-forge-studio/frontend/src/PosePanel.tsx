// Posing the robot's joints, saving the pose as its starting one, and standing it on the ground
import { useContext, useEffect, useMemo, useRef, useState } from "react";
import { api, errorMessage } from "./api";
import type { RobotJoint, RobotPose, RobotPreview, SpecData } from "./api";
import {
  actuatorManagers,
  defaultPose,
  groundHeight,
  jointRange,
  movableJoints,
  saveDefaultPose,
  setHeight,
} from "./pose";
import { FormContext, pointing } from "./formContext";
import { NumberInput } from "./inputs";
import { exactPattern } from "./spec";
import type { SpecEdit } from "./useSpecHistory";

/** The joint positions shown, and Genesis's pose of the robot with them. */
export interface Posing {
  joints: Record<string, number> | null;
  setJoint: (name: string, value: number) => void;
  /** Set every joint back to the spec's default_pos */
  loadDefaults: () => void;
  pose: RobotPose | null;
  /**
   * The z of the robot's lowest point where the spec places it now. Null if it has no collision
   * shapes, and undefined until Genesis has measured this robot.
   */
  lowest: number | null | undefined;
  error: string | null;
  /** Stand the robot on the ground once Genesis has measured it, as a robot just picked is */
  placeOnGround: () => void;
}

/** A joint's position, as a slider over its range and a number. */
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
        step={(high - low) / 500}
        value={value}
        aria-label={joint.name}
        onChange={(e) => posing.setJoint(joint.name, Number(e.target.value))}
      />
      <NumberInput value={Number(value.toFixed(4))} step={0.01} onChange={(v) => posing.setJoint(joint.name, v)} />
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
  const currentZ = spec.scene.robot.pos?.[2] ?? 0;
  const lowest = posing.lowest ?? null;
  const height = lowest === null ? null : groundHeight(currentZ, lowest);
  const off = height === null ? null : currentZ - height;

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
            disabled={!posing.joints || !!actuators.unreadable || !actuators.joints.length}
            title={actuators.unreadable ?? `Write this pose into ${actuators.id}'s default_pos`}
            onClick={() => edit((d) => saveDefaultPose(d, actuators, posing.joints!))}
          >
            Save to {actuators.id}
          </button>
        ))}
      </div>
      {!managers.length && joints.length > 0 && (
        <p className="muted small">Add an ActuatorManager to save a pose: its default_pos is where the joints start.</p>
      )}

      <h4>Height</h4>
      {height === null ? (
        <p className="muted small">
          {posing.lowest === null ? "The robot has no collision shapes to stand on." : "Measuring the robot…"}
        </p>
      ) : (
        <>
          <p className="doc">
            Posed like this, the robot's lowest point is at z = <span className="mono">{lowest!.toFixed(4)}</span>, so
            it stands on the ground at z = <span className="mono">{height.toFixed(3)}</span>
            {off !== null && Math.abs(off) >= 0.0005 && (
              <>
                {" "}
                ({off > 0 ? `${off.toFixed(3)} m above` : `${(-off).toFixed(3)} m into`} the ground at its current
                height)
              </>
            )}
            . This uses the collision shapes, which are what touch the ground.
          </p>
          <div className="row-actions">
            <button
              className="button secondary"
              disabled={Math.abs(currentZ - height) < 0.0005}
              onClick={() => edit((d) => setHeight(d, height))}
            >
              Place on ground
            </button>
          </div>
          <p className="muted small">
            Sets <span className="mono">scene.robot.pos</span>, which a reset puts it back to.
          </p>
        </>
      )}
    </>
  );
}

type RobotSection = SpecData["scene"]["robot"];

const heightOf = (robot: RobotSection) => robot.pos?.[2] ?? 0;

/**
 * The z of the robot's lowest point where the spec places it now. Genesis takes a moment to measure
 * a robot again after it moves, so this adds how far it has moved since the last measurement.
 *
 * Returns undefined when the measurement is of another robot, or of this one turned another way.
 */
function lowestNow(robot: RobotSection, measuredRobot: string, lowest: number | null): number | null | undefined {
  const measured = JSON.parse(measuredRobot) as RobotSection;
  const withoutPos = (section: RobotSection) => JSON.stringify({ ...section, pos: undefined });
  if (withoutPos(robot) !== withoutPos(measured)) return undefined;
  if (lowest === null) return null;
  return lowest + heightOf(robot) - heightOf(measured);
}

/**
 * Posing the robot: the joint positions it's shown in, and the preview with its links where
 * Genesis posed them, for the 3D view and the inspector.
 */
export function usePosing(
  experimentId: string,
  spec: SpecData | null,
  preview: RobotPreview | null,
  ready: boolean,
  edit: SpecEdit,
) {
  const [joints, setJoints] = useState<Record<string, number> | null>(null);

  // The robot stands in the spec's default_pos, and moves to it again whenever that changes.
  // Other edits leave alone the joints someone is posing.
  const stance = useMemo(
    () => (spec && preview ? JSON.stringify(defaultPose(spec, movableJoints(preview))) : null),
    [spec, preview],
  );
  useEffect(() => {
    if (stance) setJoints(JSON.parse(stance));
  }, [stance]);

  const { pose, measured, error } = usePose(experimentId, spec?.scene.robot, joints, ready);

  // Set when a robot is picked, to put it on the ground once its preview arrives. `from` is the
  // old preview, so we can wait for the new one.
  const grounding = useRef<{ from: RobotPreview | null } | null>(null);
  useEffect(() => {
    if (!grounding.current || !spec || !pose || !measured || preview === grounding.current.from) return;
    if (JSON.stringify(measured.joints) !== stance || measured.robot !== JSON.stringify(spec.scene.robot)) return;
    grounding.current = null;
    const { lowest } = pose;
    if (lowest !== null) edit((d) => setHeight(d, groundHeight(spec.scene.robot.pos?.[2] ?? 0, lowest)));
  }, [spec, preview, stance, pose, measured, edit]);

  const posed = useMemo((): RobotPreview | null => {
    if (!preview || !pose) return preview;
    const byName = new Map(pose.links.map((l) => [l.name, l]));
    return {
      ...preview,
      links: preview.links.map((l) => {
        const p = byName.get(l.name);
        return p ? { ...l, pos: p.pos, quat: p.quat } : l;
      }),
    };
  }, [preview, pose]);

  const posing: Posing = {
    joints,
    setJoint: (name, value) => setJoints((current) => ({ ...(current ?? {}), [name]: value })),
    loadDefaults: () => spec && preview && setJoints(defaultPose(spec, movableJoints(preview))),
    pose,
    lowest: spec && pose && measured ? lowestNow(spec.scene.robot, measured.robot, pose.lowest) : undefined,
    error,
    placeOnGround: () => {
      grounding.current = { from: preview };
    },
  };
  return { posing, posed };
}

/**
 * Genesis's pose of the robot with these joint positions, placed where the spec says.
 *
 * One request is in flight at a time, and the next sends whatever is newest by then, so
 * dragging a slider never queues up stale poses.
 */
function usePose(
  experimentId: string,
  robot: SpecData["scene"]["robot"] | undefined,
  joints: Record<string, number> | null,
  ready: boolean,
) {
  const [pose, setPose] = useState<RobotPose | null>(null);
  // What the pose shown was measured for: the robot section, as JSON, and the joints
  const [measured, setMeasured] = useState<{ robot: string; joints: Record<string, number> } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const busy = useRef(false);
  const waiting = useRef<{ robot: unknown; joints: Record<string, number> } | null>(null);

  // Compare the robot section as JSON, because every spec edit makes a new object
  const robotJson = JSON.stringify(robot ?? null);
  const body = useMemo(
    () => (ready && robot && joints ? { robot: JSON.parse(robotJson), joints } : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [ready, robotJson, joints],
  );

  useEffect(() => {
    if (!body) return;
    const send = async (next: { robot: unknown; joints: Record<string, number> }) => {
      busy.current = true;
      try {
        setPose(await api.pose(experimentId, next.robot, next.joints));
        setMeasured({ robot: JSON.stringify(next.robot), joints: next.joints });
        setError(null);
      } catch (e) {
        setError(errorMessage(e));
      } finally {
        busy.current = false;
        const after = waiting.current;
        waiting.current = null;
        if (after) send(after);
      }
    };
    if (busy.current) waiting.current = body;
    else send(body);
  }, [body, experimentId]);

  return { pose, measured, error };
}
