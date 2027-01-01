import { useContext, useEffect, useRef } from "react";
import { FormContext } from "./formContext";

/** Whether the search went to the setting at this path. It scrolls to the element that gets the ref. */
export function useSearchedFor(path: string | undefined) {
  const { shownSetting } = useContext(FormContext);
  const isSearchedFor = path !== undefined && shownSetting?.path === path;
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (isSearchedFor) ref.current?.scrollIntoView({ block: "center" });
  }, [isSearchedFor, shownSetting]);
  return { ref, isSearchedFor };
}
