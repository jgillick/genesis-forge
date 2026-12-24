import { useContext } from "react";
import { FormContext } from "../forms/formContext";

/** Returns a function that says whether any of the spec's problems has a path that starts with this. */
export function useHasProblemUnder() {
  const { problems } = useContext(FormContext);
  return (path: string) => problems.some((problem) => problem.where.startsWith(path));
}
