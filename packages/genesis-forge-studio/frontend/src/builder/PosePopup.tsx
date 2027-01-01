import { useState } from "react";
import { PosePanel } from "../robot/PosePanel";
import { useBuilder } from "./BuilderContext";

/** The pose sliders. They sit over the 3D view, so you can watch the robot while you move them. */
export function PosePopup() {
  const { preview } = useBuilder();
  const [isOpen, setIsOpen] = useState(false);
  if (!preview) return null;
  return (
    <div className={`pose-float${isOpen ? " open" : ""}`}>
      <button className="panel-title as-button" onClick={() => setIsOpen(!isOpen)} aria-expanded={isOpen}>
        <span>Pose</span>
        <span className="muted">{isOpen ? "Hide" : "Show"}</span>
      </button>
      {isOpen && (
        <div className="pose-float-body">
          <PosePanel />
        </div>
      )}
    </div>
  );
}
