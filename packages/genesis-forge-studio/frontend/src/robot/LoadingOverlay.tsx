import { Stage, StageList } from "../runs/Stages";
import type { PreviewStage } from "../shared/api";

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

/** Covers the view while the robot loads, or when Genesis couldn't build it. */
export function LoadingOverlay({ error, stage }: { error: string | null; stage: PreviewStage | null }) {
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
