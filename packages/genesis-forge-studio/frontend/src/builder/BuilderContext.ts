// What the builder's panels share: the spec being edited, and what's open and selected
import { createContext, useContext } from "react";
import type { MutableRefObject } from "react";
import type { Registry, RobotPreview, SpecData } from "../shared/api";
import type { Posing } from "../robot/usePosing";
import type { ViewHandle } from "../robot/view";
import type { Mount, Selection } from "./selection";
import type { SpecEdit } from "./useSpecHistory";

export interface BuilderContextValue {
  experimentId: string;
  spec: SpecData;
  /** Changes the spec, as a step you can undo */
  edit: SpecEdit;
  /** The catalog of classes and functions, or null until it's read */
  registry: Registry | null;
  /** The robot in its current pose, or null until it's loaded */
  preview: RobotPreview | null;
  posing: Posing;
  /** Moves the 3D view to the spec's camera, and reads where the 3D view is */
  view: MutableRefObject<ViewHandle | null>;
  selection: Selection;
  select: (selection: Selection) => void;
  addSensor: (mount: Mount, type: string) => void;
  /** Adds a manager of this class, and opens it */
  addManager: (className: string) => void;
}

export const BuilderContext = createContext<BuilderContextValue | null>(null);

/** What the builder shares. Only for components inside it. */
export function useBuilder(): BuilderContextValue {
  const builder = useContext(BuilderContext);
  if (!builder) throw new Error("useBuilder needs to be inside the Builder");
  return builder;
}
