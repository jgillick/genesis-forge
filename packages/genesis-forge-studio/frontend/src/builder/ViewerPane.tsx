import type { NameTarget } from "../forms/formContext";
import { RobotView } from "../robot/RobotView";
import { useBuilder } from "./BuilderContext";
import { ContactLinks } from "./ContactLinks";
import { highlightedLinks } from "./highlightedLinks";
import type { OpenManager } from "./layout";
import { PosePopup } from "./PosePopup";
import { onTheRobot } from "./selection";
import { UseCurrentPose } from "./UseCurrentPose";
import type { RobotPreviewState } from "./useRobotPreview";

interface ViewerPaneProps {
  /** Whether Genesis is still building the robot, and what went wrong if it failed */
  robot: RobotPreviewState;
  open: OpenManager | null;
  /** The joints or links to show on the robot in place of the selection's */
  pointed: NameTarget | null;
  /** Whether the 3D view has the most room. Otherwise it's small, in a corner. */
  isLarge: boolean;
  /** Whether you've expanded the 3D view */
  pinned: boolean;
  onPin: (pinned: boolean) => void;
  onMoveSensor: (name: string, pos: number[], euler: number[]) => void;
}

/** The robot in 3D, and the buttons over it. */
export function ViewerPane({ robot, open, pointed, isLarge, pinned, onPin, onMoveSensor }: ViewerPaneProps) {
  const { spec, registry, preview, selection } = useBuilder();
  const isContactManager = open?.info?.type === "contact";
  const canShrink = isLarge && pinned && !onTheRobot(selection);
  return (
    <>
      <div className="viewer-host">
        <RobotView
          loading={robot.loading}
          stage={robot.stage}
          error={robot.error}
          highlight={highlightedLinks(spec, registry, preview, selection, pointed)}
          onMoveSensor={onMoveSensor}
        />
        {!isLarge && (
          // This button covers the whole small view, so a click enlarges it and doesn't turn the robot
          <button
            className="mini-expand"
            onClick={() => onPin(true)}
            title="Show the robot large"
            aria-label="Show the robot large"
          />
        )}
        <PosePopup />
      </div>
      {/* The 3D view cuts off what's outside it. These sit above the small view, so they're not in it. */}
      <div className="viewer-actions">
        {isContactManager && isLarge && preview && (
          <ContactLinks manager={open.manager} links={preview.links.map((link) => link.name)} />
        )}
        {open && <UseCurrentPose managerId={open.manager.id} />}
        {canShrink && (
          <button className="button secondary" onClick={() => onPin(false)} title="Give the settings the room">
            Shrink the robot
          </button>
        )}
      </div>
    </>
  );
}
