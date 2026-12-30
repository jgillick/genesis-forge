// What's open in the builder: a part of the spec, one of its rows, or something on the robot
import { useCallback, useEffect, useRef, useState } from "react";
import type { ShownSetting } from "../forms/formContext";
import { hashParams, navigate, setHash } from "../app/nav";
import { onlyLookedAt, selectionFromHash, selectionHashItem } from "./selection";
import type { Selection } from "./selection";

interface OpenState {
  selection: Selection;
  /** What the panel shows while the selection is a quick look at a link or site */
  page: Selection;
  /** A setting to show, which its form may have left out because it isn't set */
  setting: ShownSetting | null;
}

// Where a spec opens
const FIRST_OPEN: Selection = { kind: "part", part: "robot" };

/** Opens a selection. A quick look keeps the page that's open. */
const opened = (selection: Selection, page: Selection): OpenState => ({
  selection,
  page: onlyLookedAt(selection) ? page : selection,
  setting: null,
});

export function useBuilderPanels(experimentId: string) {
  const [open, setOpen] = useState<OpenState>(() => opened(selectionFromHash(experimentId) ?? FIRST_OPEN, FIRST_OPEN));
  const { selection, page, setting } = open;

  // What's open is kept in the URL, so a reload opens it again
  useEffect(() => {
    const params = hashParams();
    const item = selectionHashItem(selection);
    if (item) params.set("item", item);
    else params.delete("item");
    setHash(params);
  }, [selection]);
  // Back and Forward change the URL, so open what it names now, if it's still for this spec
  useEffect(() => {
    const onPop = () => {
      const urlExperiment = hashParams().get("experiment");
      if (urlExperiment !== experimentId) return;
      setOpen((current) => opened(selectionFromHash(experimentId) ?? null, current.page));
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [experimentId]);

  // The callbacks below read what's open from this ref, so they stay the same
  const openRef = useRef(open);
  openRef.current = open;

  /**
   * Open something. Clicking a link or site is a quick look, which leaves the panel as it is. Null
   * closes a quick look, or else the panel.
   */
  const select = useCallback((requested: Selection, settingPath?: string) => {
    navigate();
    const current = openRef.current;
    const closesQuickLook = !requested && onlyLookedAt(current.selection);
    const next = closesQuickLook ? current.page : requested;
    const nextPage = onlyLookedAt(next) ? current.page : next;
    setOpen({ selection: next, page: nextPage, setting: settingPath === undefined ? null : { path: settingPath } });
  }, []);

  return { selection, page, setting, select };
}

export type BuilderPanels = ReturnType<typeof useBuilderPanels>;
