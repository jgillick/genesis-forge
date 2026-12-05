// Posing the robot's joints, saving the pose as its starting one, and standing it on the ground
import type { RobotJoint, RobotPose, RobotPreview, SpecData } from "./api";
import {
  actuatorManagers,
  countResetPositions,
  groundHeight,
  jointRange,
  movableJoints,
  saveDefaultPose,
  setHeight,
} from "./pose";
import { useContext } from "react";
import { FormContext, NumberInput, pointing } from "./SchemaForm";
import { exactPattern } from "./spec";

/** The joint positions shown, and Genesis's pose of the robot with them. */
export interface Posing {
  joints: Record<string, number> | null;
  setJoint: (name: string, value: number) => void;
  /** Set every joint back to the spec's default_pos */
  loadDefaults: () => void;
  pose: RobotPose | null;
  error: string | null;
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
  preview: RobotPreview | null;
  posing: Posing;
  edit: (change: (draft: SpecData) => void) => void;
}

export function PosePanel({ spec, preview, posing, edit }: PosePanelProps) {
  if (!preview) return <p className="muted">The joints show once the robot is built.</p>;
  const joints = movableJoints(preview);
  const managers = actuatorManagers(spec, joints);
  const currentZ = spec.scene.robot.pos?.[2] ?? 0;
  const lowest = posing.pose?.lowest ?? null;
  const height = lowest === null ? null : groundHeight(currentZ, lowest);
  const resets = countResetPositions(spec);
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
        <button className="button secondary" onClick={posing.loadDefaults} title="Every joint back to the spec's default_pos">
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
          {posing.pose ? "The robot has no collision shapes to stand on." : "Measuring the robot…"}
        </p>
      ) : (
        <>
          <p className="doc">
            Posed like this, the robot's lowest point is at z = <span className="mono">{lowest!.toFixed(4)}</span>, so
            it stands on the ground at z = <span className="mono">{height.toFixed(3)}</span>
            {off !== null && Math.abs(off) >= 0.0005 && (
              <> ({off > 0 ? `${off.toFixed(3)} m above` : `${(-off).toFixed(3)} m into`} the ground at its current height)</>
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
            Sets <span className="mono">scene.robot.pos</span>
            {resets > 0 && (
              <>
                {" "}
                and {resets === 1 ? "the" : `all ${resets}`} <span className="mono">reset.position</span> function
                {resets === 1 ? "" : "s"}, which put{resets === 1 ? "s" : ""} it back there on reset
              </>
            )}
            .
          </p>
        </>
      )}
    </>
  );
}
