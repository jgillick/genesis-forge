import { actuatorManagers, movableJoints, saveDefaultPose } from "../robot/pose";
import { useBuilder } from "./BuilderContext";

/** A button that writes the robot's current pose into the open ActuatorManager's default_pos. */
export function UseCurrentPose({ managerId }: { managerId: string }) {
  const { spec, preview, posing, edit } = useBuilder();
  const actuators =
    preview && actuatorManagers(spec, movableJoints(preview)).find((candidate) => candidate.id === managerId);
  if (!actuators) return null;

  const { joints } = posing;
  const canSave = !actuators.unreadable && actuators.joints.length > 0 && joints !== null;
  const savePose = () => {
    if (joints) edit((draft) => saveDefaultPose(draft, actuators, joints));
  };
  return (
    <button
      className="button secondary"
      disabled={!canSave}
      title={
        actuators.unreadable ?? `Write the robot's current pose, as Pose sets it, into ${actuators.id}'s default_pos`
      }
      onClick={savePose}
    >
      Use current pose
    </button>
  );
}
