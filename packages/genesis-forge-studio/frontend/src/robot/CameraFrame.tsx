import type { CSSProperties } from "react";
import { CrossIcon } from "../shared/CrossIcon";

interface CameraFrameProps {
  /** The width of the camera's picture over its height */
  aspect: number;
  onClose: () => void;
}

/** Marks the part of the view that the spec's camera records. */
export function CameraFrame({ aspect, onClose }: CameraFrameProps) {
  return (
    <div className="camera-frame" style={{ "--aspect": aspect } as CSSProperties}>
      <span className="camera-frame-label">
        What the camera records
        <button aria-label="Stop looking through the camera" title="Stop looking through the camera" onClick={onClose}>
          <CrossIcon />
        </button>
      </span>
    </div>
  );
}
