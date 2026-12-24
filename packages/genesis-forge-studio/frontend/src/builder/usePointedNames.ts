import { useCallback, useEffect, useState } from "react";
import type { NameTarget } from "../forms/formContext";
import type { Selection } from "./selection";

/**
 * The joints or links named by the field you're hovering, or else by the field you're typing in.
 * The robot shows them in place of the selection's.
 */
export function usePointedNames(selection: Selection) {
  const [pointed, setPointed] = useState<{ hover: NameTarget | null; focus: NameTarget | null }>({
    hover: null,
    focus: null,
  });
  const pointAt = useCallback(
    (how: "hover" | "focus", target: NameTarget | null) => setPointed((previous) => ({ ...previous, [how]: target })),
    [],
  );
  // A field that disappears with the selection never sends mouseleave or blur, so clear both here
  useEffect(() => setPointed({ hover: null, focus: null }), [selection]);
  return { pointed: pointed.hover ?? pointed.focus, pointAt };
}
