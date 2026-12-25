import { useContext } from "react";
import { FormContext } from "../forms/formContext";
import { useBuilder } from "./BuilderContext";
import { OutlineItem } from "./OutlineItem";
import { selectionFor } from "./selection";
import type { ScenePart } from "./selection";

interface ScenePartItemProps {
  part: ScenePart;
  label: string;
  detail?: string;
}

/** The outline's button for a part of the scene, or for the training settings or imports. */
export function ScenePartItem({ part, label, detail }: ScenePartItemProps) {
  const { spec } = useBuilder();
  const { problems } = useContext(FormContext);
  const hasProblems = problems.some((problem) => {
    const place = selectionFor(problem.where, spec);
    return place?.kind === "scene" && place.part === part;
  });
  return <OutlineItem target={{ kind: "scene", part }} label={label} detail={detail} hasProblems={hasProblems} />;
}
