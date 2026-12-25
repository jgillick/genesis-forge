import { useContext } from "react";
import { FormContext } from "./formContext";

/** The problems the server found at exactly this path. */
export function Problems({ path }: { path: string }) {
  const { problems } = useContext(FormContext);
  const problemsHere = problems.filter((problem) => problem.where === path);
  if (!problemsHere.length) return null;
  return (
    <ul className="field-problems">
      {problemsHere.map((problem, index) => (
        <li key={index}>{problem.message}</li>
      ))}
    </ul>
  );
}
