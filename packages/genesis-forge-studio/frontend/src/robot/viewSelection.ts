import type { Selection } from "../builder/selection";
import type { RobotPreview, RobotSite, SensorData } from "../shared/api";

/** What the 3D view shows as selected. At most one of these is set. */
interface ViewSelection {
  link: string | null;
  /** Undefined if the robot doesn't have the selected site */
  site: RobotSite | undefined;
  sensor: string | null;
  /** A group of objects */
  object: string | null;
}

/** The part of the selection that the 3D view shows. */
export function viewSelection(selection: Selection, preview: RobotPreview | null): ViewSelection {
  return {
    link: selection?.kind === "link" ? selection.name : null,
    site: selection?.kind === "site" ? preview?.sites.find((site) => site.name === selection.name) : undefined,
    sensor: selection?.kind === "sensor" ? selection.name : null,
    object: selection?.kind === "object" ? selection.name : null,
  };
}

/** Whether a sensor can be dragged. A sensor on a site stays where the site is. */
export const canDrag = (sensor: string | null, sensors: Record<string, SensorData> | undefined) =>
  sensor !== null && !sensors?.[sensor]?.site;
