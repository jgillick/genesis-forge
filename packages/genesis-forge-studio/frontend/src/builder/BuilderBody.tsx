import { useRef } from "react";
import type { CSSProperties } from "react";
import type { NameTarget } from "../forms/formContext";
import type { NeededPart } from "../parts/missingParts";
import { PartPage } from "../parts/PartPage";
import { PartRail } from "../parts/PartRail";
import { partNamed } from "../parts/parts";
import type { PartId } from "../parts/parts";
import { rowKeyOf } from "../parts/specRows";
import { useIsNarrow } from "../parts/useIsNarrow";
import { useBuilder } from "./BuilderContext";
import { PanelResizer } from "./PanelResizer";
import type { BuilderPanels } from "./useBuilderPanels";
import { usePanelWidth } from "./usePanelWidth";
import type { RobotPreviewState } from "./useRobotPreview";
import { ViewerPane } from "./ViewerPane";

interface BuilderBodyProps {
  panels: BuilderPanels;
  /** The part in the panel, or null while the panel is closed */
  part: PartId | null;
  /** Whether the part takes the whole width, with settings beside its list */
  isWide: boolean;
  missing: NeededPart[];
  robot: RobotPreviewState;
  /** The joints or links to show on the robot in place of the selection's */
  pointed: NameTarget | null;
  onMoveSensor: (name: string, pos: number[], euler: number[]) => void;
}

/**
 * The builder under the top bar: the rail of parts, the open one's panel, and the robot in 3D if there's a use for it.
 */
export function BuilderBody({ panels, part, isWide, missing, robot, pointed, onMoveSensor }: BuilderBodyProps) {
  const { spec, registry } = useBuilder();
  const isNarrow = useIsNarrow();
  const panel = useRef<HTMLElement>(null);
  const [panelWidth, setPanelWidth] = usePanelWidth();
  const widthStyle = panelWidth === null ? undefined : ({ "--panel-width": `${panelWidth}px` } as CSSProperties);
  // The robot stays loaded while it's out of view, so it's there as soon as you go back to it
  const hidesRobot = part !== null && !partNamed(part).showsRobot;
  return (
    <div className={`builder-body${hidesRobot ? " robot-hidden" : ""}`} style={widthStyle}>
      <PartRail current={part} missing={missing} />
      {part && (
        // Keyed, so each part starts at its top. A row that opens then scrolls itself into view.
        <main key={part} ref={panel} className={`part-panel${isWide ? " wide" : ""}`}>
          <PartPage part={part} openRow={rowKeyOf(panels.page, spec, registry)} missing={missing} isWide={isWide} />
        </main>
      )}
      {part && !hidesRobot && !isNarrow && <PanelResizer panel={panel} onResize={setPanelWidth} />}
      <ViewerPane robot={robot} pointed={pointed} onMoveSensor={onMoveSensor} />
    </div>
  );
}
