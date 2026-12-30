import { useContext, useMemo } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { selectionFor } from "../builder/selection";
import { FormContext } from "../forms/formContext";
import { partOf, rowKeyOf } from "./specRows";

/** The keys of the rows that have problems, and the parts those rows are in. */
export function useProblemRows() {
  const { spec, registry, rows } = useBuilder();
  const { problems } = useContext(FormContext);
  return useMemo(() => {
    const selections = problems.map((problem) => selectionFor(problem.where, spec));
    return {
      rowsWithProblems: new Set(selections.map((selection) => rowKeyOf(selection, spec, registry))),
      partsWithProblems: new Set(selections.map((selection) => partOf(selection, rows, spec, registry))),
    };
  }, [problems, spec, registry, rows]);
}
