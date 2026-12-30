import { useMemo } from "react";
import type { Registry, RobotPreview, SpecData, SpecProblem } from "../shared/api";
import type { CodeRequest } from "../code/templates";
import type { FormContextValue, ShownSetting } from "../forms/formContext";
import { movableJoints } from "../robot/pose";
import { refTargets } from "../shared/refs";
import { selectionForRef } from "./selection";
import type { Selection } from "./selection";

interface FormContextOptions {
  spec: SpecData | null;
  registry: Registry | null;
  problems: SpecProblem[];
  /** The names of your own modules next to the spec */
  codeModules: string[];
  openCode: (request: CodeRequest) => void;
  preview: RobotPreview | null;
  pointAt: NonNullable<FormContextValue["pointAt"]>;
  select: (selection: Selection) => void;
  shownSetting: ShownSetting | null;
}

/** What the forms in the builder share. */
export function useFormContextValue({
  spec,
  registry,
  problems,
  codeModules,
  openCode,
  preview,
  pointAt,
  select,
  shownSetting,
}: FormContextOptions): FormContextValue {
  return useMemo(
    () => ({
      registry,
      targets: spec ? refTargets(spec, registry) : [],
      managers: spec?.managers ?? [],
      problems,
      code: { modules: codeModules, open: openCode },
      names: preview
        ? {
            joint: movableJoints(preview).map((joint) => joint.name),
            link: preview.links.map((link) => link.name),
            merged: preview.merged_links ?? [],
          }
        : undefined,
      pointAt,
      shownSetting,
      open: (ref: string) => spec && select(selectionForRef(ref, spec)),
    }),
    [registry, spec, problems, codeModules, openCode, preview, pointAt, select, shownSetting],
  );
}
