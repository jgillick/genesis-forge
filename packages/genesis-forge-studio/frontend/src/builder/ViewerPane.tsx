import type { NameTarget } from "../forms/formContext";
import { LinkInspector } from "../inspectors/LinkInspector";
import { SiteInspector } from "../inspectors/SiteInspector";
import { RobotView } from "../robot/RobotView";
import { useBuilder } from "./BuilderContext";
import { ContactLinks } from "./ContactLinks";
import { highlightedLinks } from "./highlightedLinks";
import { openManagerOf } from "./openManager";
import { PosePopup } from "./PosePopup";
import type { RobotPreviewState } from "./useRobotPreview";

interface ViewerPaneProps {
  /** Whether Genesis is still building the robot, and what went wrong if it failed */
  robot: RobotPreviewState;
  /** The joints or links to show on the robot in place of the selection's */
  pointed: NameTarget | null;
  onMoveSensor: (name: string, pos: number[], euler: number[]) => void;
}

/** The robot in 3D, the buttons over it, and what you've clicked on it. */
export function ViewerPane({ robot, pointed, onMoveSensor }: ViewerPaneProps) {
  const { spec, registry, preview, selection } = useBuilder();
  const open = openManagerOf(spec, registry, selection);
  const isContactManager = open?.info?.type === "contact";
  return (
    <aside className="robot-pane" aria-label="Robot">
      <div className="viewer-host">
        <RobotView
          loading={robot.loading}
          stage={robot.stage}
          error={robot.error}
          highlight={highlightedLinks(spec, registry, preview, selection, pointed)}
          onMoveSensor={onMoveSensor}
        />
        <PosePopup />
      </div>
      {isContactManager && preview && (
        <ContactLinks manager={open.manager} links={preview.links.map((link) => link.name)} />
      )}
      {selection?.kind === "link" && <LinkInspector name={selection.name} />}
      {selection?.kind === "site" && <SiteInspector name={selection.name} />}
    </aside>
  );
}
