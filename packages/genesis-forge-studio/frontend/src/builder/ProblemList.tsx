import { useContext } from "react";
import { FormContext } from "../forms/formContext";
import { useBuilder } from "./BuilderContext";
import { selectionFor } from "./selection";

/** The spec's problems. Click one to open the part of the spec it's in. */
export function ProblemList({ onClose }: { onClose: () => void }) {
  const { spec, select } = useBuilder();
  const { problems } = useContext(FormContext);
  return (
    <ul className="popover problem-list">
      {problems.map((problem, index) => (
        <li key={index}>
          <button
            onClick={() => {
              select(selectionFor(problem.where, spec));
              onClose();
            }}
          >
            <span className="mono">{problem.where}</span> {problem.message}
          </button>
        </li>
      ))}
    </ul>
  );
}
