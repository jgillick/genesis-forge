import { useEffect, useMemo, useRef, useState } from "react";
import type { SpecEdit } from "../builder/useSpecHistory";
import type { RobotPreview, SpecData } from "../shared/api";
import { defaultPose, groundHeight, heightOf, JointPositions, movableJoints, RobotSection, setHeight } from "./pose";
import { usePose } from "./usePose";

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
  /** Whether Genesis is still working out the pose, which takes seconds while it starts */
  isPosing: boolean;
  /** Stand a robot that was just picked on the ground, once Genesis has measured it */
  placeOnGround: () => void;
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
 * the preview with each link where Genesis posed it, for the 3D view and the settings.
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

  const { pose, measured, error, isPosing } = usePose(experimentId, spec?.scene.robot, joints, defaultPoseJson, ready);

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
    isPosing,
    placeOnGround: () => {
      pendingPlacement.current = { oldPreview: preview };
    },
  };
  return { posing, posed };
}
