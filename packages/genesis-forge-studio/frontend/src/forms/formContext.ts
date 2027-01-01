// What the fields of a form share: the class catalog, what a $ref can point to, the spec's
// problems, the robot's names, and the label of the setting a field is in
import { createContext, useContext } from "react";
import type { ManagerData, Registry, SpecProblem } from "../shared/api";
import type { RefTarget } from "../shared/refs";
import type { CodeRequest } from "../code/templates";

export interface FormContextValue {
  registry: Registry | null;
  targets: RefTarget[];
  problems: SpecProblem[];
  /** The spec's managers, for the settings that depend on another manager's, like a reward's name */
  managers: ManagerData[];
  /** Your own modules next to the spec, and a function that opens one in the code editor */
  code?: { modules: string[]; open: (request: CodeRequest) => void };
  /**
   * The names of the robot's movable joints and links, for the name pickers. `merged` has the
   * links in the robot's file that were merged into their parents.
   */
  names?: { joint: string[]; link: string[]; merged: string[] };
  /** Highlight joints or links on the robot while a field that names them is hovered or focused */
  pointAt?: (how: "hover" | "focus", target: NameTarget | null) => void;
  /** A setting to show, even if its form leaves it out because it isn't set */
  shownSetting?: ShownSetting | null;
  /** Go to what a $ref points to, like a manager by its id */
  open?: (ref: string) => void;
}

/** A setting the search went to. It's a new object each time, so searching for the same one again shows it again. */
export interface ShownSetting {
  path: string;
}

/** Joints or links, by the patterns a field names them with. */
export interface NameTarget {
  kind: "joint" | "link";
  patterns: string[];
}

/**
 * Event handlers that highlight a field's joints or links on the robot, while the field is
 * hovered or something in it has the focus.
 */
export function pointing(pointAt: FormContextValue["pointAt"], target: NameTarget) {
  return {
    onMouseEnter: () => pointAt?.("hover", target),
    onMouseLeave: () => pointAt?.("hover", null),
    onFocus: () => pointAt?.("focus", target),
    onBlur: () => pointAt?.("focus", null),
  };
}

export const FormContext = createContext<FormContextValue>({ registry: null, targets: [], problems: [], managers: [] });

/** Whether a form has the room to show every setting, rather than put the ones that aren't set behind a button. */
export const ShowAllSettingsContext = createContext(false);

/** The label of the setting around a field. Screen readers read it as the field's name. */
export const FieldLabelContext = createContext<string | undefined>(undefined);

/** The name to give a field for screen readers: its own label, or else the label of the setting it's in. */
export function useFieldLabel(ownLabel?: string): string | undefined {
  const settingLabel = useContext(FieldLabelContext);
  return ownLabel ?? settingLabel;
}

/** The name of one part of a setting, like "Position x". */
export const partLabel = (label: string | undefined, part: string | number) => (label ? `${label} ${part}` : `${part}`);

/** The choice in a list of functions that opens the code editor on a new function. */
export const WRITE_YOUR_OWN = "__write__";
