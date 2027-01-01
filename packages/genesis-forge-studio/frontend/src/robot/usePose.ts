import { useEffect, useMemo, useRef, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { RobotPose } from "../shared/api";
import type { JointPositions, RobotSection } from "./pose";

/** What to ask Genesis to pose: the spec's robot section, and the joint positions. */
interface PoseRequest {
  robot: unknown;
  joints: JointPositions;
  isStartingPose: boolean;
}

/**
 * Genesis's pose of the robot with these joint positions, placed where the spec says. `startingPoseJson` is the spec's
 * default_pos, which the server saves.
 *
 * One request is sent at a time. When a request finishes, only the newest change since then is
 * sent, so dragging a slider doesn't queue up old poses.
 */
export function usePose(
  experimentId: string,
  robot: RobotSection | undefined,
  joints: JointPositions | null,
  startingPoseJson: string | null,
  ready: boolean,
) {
  const [pose, setPose] = useState<RobotPose | null>(null);
  // What the pose shown was measured for: the robot section, as JSON, and the joints
  const [measured, setMeasured] = useState<{ robot: string; joints: JointPositions } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isPosing, setIsPosing] = useState(false);
  const busy = useRef(false);
  const waiting = useRef<PoseRequest | null>(null);

  // Compare the robot section as JSON, because every spec edit makes a new object
  const robotJson = JSON.stringify(robot ?? null);
  const request = useMemo(
    (): PoseRequest | null =>
      ready && robot && joints
        ? { robot: JSON.parse(robotJson), joints, isStartingPose: JSON.stringify(joints) === startingPoseJson }
        : null,
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [ready, robotJson, joints, startingPoseJson],
  );

  useEffect(() => {
    if (!request) return;
    const send = async (next: PoseRequest) => {
      busy.current = true;
      setIsPosing(true);
      try {
        const newPose = await api.pose(experimentId, next.robot, next.joints, next.isStartingPose);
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
        else setIsPosing(false);
      }
    };
    if (busy.current) waiting.current = request;
    else send(request);
  }, [request, experimentId]);

  return { pose, measured, error, isPosing };
}
