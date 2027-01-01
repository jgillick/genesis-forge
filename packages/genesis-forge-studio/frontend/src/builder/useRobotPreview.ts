// The robot for the 3D view, which Genesis builds on the server
import { useEffect, useRef, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { PreviewStage, RobotPreview, SpecData } from "../shared/api";

// How long to wait after an edit before building the robot again
const PREVIEW_DELAY_MS = 800;
// How often to ask what Genesis is doing while it builds the robot
const PREVIEW_STAGE_POLL_MS = 1000;

/** What Genesis is doing while it builds the robot. The first build is slow, so the 3D view says. */
function usePreviewStage(loading: boolean): PreviewStage | null {
  const [stage, setStage] = useState<PreviewStage | null>(null);
  useEffect(() => {
    if (!loading) {
      setStage(null);
      return;
    }
    let current = true;
    const readStage = () =>
      api.previewStage().then(
        (newStage) => current && setStage(newStage),
        () => {}, // This is only a progress note. The preview's own request reports what went wrong.
      );
    readStage();
    const timer = setInterval(readStage, PREVIEW_STAGE_POLL_MS);
    return () => {
      current = false;
      clearInterval(timer);
    };
  }, [loading]);
  return stage;
}

/** The robot as Genesis builds it: its links, joints and sites. */
export function useRobotPreview(experimentId: string, robot: SpecData["scene"]["robot"] | undefined) {
  const [preview, setPreview] = useState<RobotPreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const isFirstBuild = useRef(true);
  // Compare the robot's section as JSON, because every spec edit makes a new object. Building the
  // robot is slow, so only do it when the section has really changed.
  const robotJson = JSON.stringify(robot ?? null);

  useEffect(() => {
    const robotSection: unknown = JSON.parse(robotJson);
    if (!robotSection) return;
    let current = true;
    setLoading(true);
    // Clear the last robot's error, which would hide this robot's progress
    setError(null);
    // Only edits need the wait, since more of them may follow
    const delay = isFirstBuild.current ? 0 : PREVIEW_DELAY_MS;
    const timer = setTimeout(() => {
      isFirstBuild.current = false;
      api.robotPreview(experimentId, robotSection).then(
        (newPreview) => {
          if (!current) return;
          setPreview(newPreview);
          setError(null);
          setLoading(false);
        },
        (failure) => {
          if (!current) return;
          setError(errorMessage(failure));
          setLoading(false);
        },
      );
    }, delay);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [experimentId, robotJson]);

  const stage = usePreviewStage(loading);
  return { preview, error, loading, stage, ready: Boolean(preview) && !loading && !error };
}

export type RobotPreviewState = ReturnType<typeof useRobotPreview>;
