// Posing the robot's joints, saving the pose as the starting pose, and standing the robot on the ground
import { useBuilder } from "../builder/BuilderContext";
import { JointSlider } from "./JointSlider";
import { PlaceOnGround } from "./PlaceOnGround";
import { actuatorManagers, movableJoints, saveDefaultPose } from "./pose";

export function PosePanel() {
  const { spec, edit, preview, posing } = useBuilder();
  if (!preview) return null;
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
            <JointSlider key={joint.name} joint={joint} />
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

      <PlaceOnGround />
    </>
  );
}
