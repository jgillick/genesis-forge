// What every field of a form can reach: the catalog, what a $ref can point to, the spec's
// problems, and the robot's names. Its own module so the pickers and the form can share it.
import { createContext } from "react";
import type { Registry, SpecProblem } from "./api";
import type { RefTarget } from "./spec";
import type { CodeRequest } from "./templates";

export interface FormContextValue {
  registry: Registry | null;
  targets: RefTarget[];
  problems: SpecProblem[];
  /** Your own modules next to the spec, and opening one in the code editor */
  code?: { modules: string[]; open: (request: CodeRequest) => void };
  /**
   * The robot's movable joints and its links by name, for picking them rather than typing,
   * and the links its file has that were merged into their parents
   */
  names?: { joint: string[]; link: string[]; merged: string[] };
  /** Show these joints or links on the robot, while a field naming them is hovered or in use */
  pointAt?: (how: "hover" | "focus", target: NameTarget | null) => void;
  /** Go to what a $ref points to, like a manager by its id */
  open?: (ref: string) => void;
}

/** Joints or links, by the patterns a field names them with. */
export interface NameTarget {
  kind: "joint" | "link";
  patterns: string[];
}

/**
 * Handlers that show a field's joints or links on the robot while the field is hovered, or
 * while something in it has focus, so a pattern's joints can be seen as it's written.
 */
export function pointing(pointAt: FormContextValue["pointAt"], target: NameTarget) {
  return {
    onMouseEnter: () => pointAt?.("hover", target),
    onMouseLeave: () => pointAt?.("hover", null),
    onFocus: () => pointAt?.("focus", target),
    onBlur: () => pointAt?.("focus", null),
  };
}

export const FormContext = createContext<FormContextValue>({ registry: null, targets: [], problems: [] });

// Picking it in a function's list opens the editor on a new one instead
export const WRITE_YOUR_OWN = "__write__";
