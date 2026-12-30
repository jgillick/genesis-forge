// What's open in the builder: a part of the spec, one of its rows, or something on the robot
import { useCallback, useEffect, useRef, useState } from "react";
import { hashParams, navigate, setHash } from "../app/nav";
import { onlyLookedAt, parseSelection, selectionFromHash, selectionHashItem } from "./selection";
import type { Selection } from "./selection";

interface OpenState {
  selection: Selection;
  /** What the panel shows while the selection is a quick look at a link or site */
  page: Selection;
  /** The path of a setting to show, which its form may have left out because it isn't set */
  setting: string | null;
}

// Where a spec starts, with the robot to pick
const FIRST_OPEN: Selection = { kind: "part", part: "robot" };

const opened = (selection: Selection): OpenState => ({
  selection,
  page: onlyLookedAt(selection) ? null : selection,
  setting: null,
});

export function useBuilderPanels(experimentId: string) {
  // The last thing you had open in each spec, to go back to it. It's empty if you closed the panel.
  const rememberedKey = `gf-studio:open:${experimentId}`;
  const [open, setOpen] = useState<OpenState>(() => {
    const remembered = localStorage.getItem(rememberedKey);
    const first = remembered === null ? FIRST_OPEN : (parseSelection(remembered) ?? null);
    return opened(selectionFromHash(experimentId) ?? first);
  });
  const { selection, page, setting } = open;

  // What's open is kept in the URL, so a reload opens it again
  useEffect(() => {
    const params = hashParams();
    const item = selectionHashItem(selection);
    if (item) params.set("item", item);
    else params.delete("item");
    setHash(params);
  }, [selection]);
  useEffect(() => localStorage.setItem(rememberedKey, selectionHashItem(page) ?? ""), [rememberedKey, page]);
  // Back and Forward change the URL, so open what it names now, if it's still for this spec
  useEffect(() => {
    const onPop = () => {
      const urlExperiment = hashParams().get("experiment");
      if (urlExperiment !== experimentId) return;
      setOpen(opened(selectionFromHash(experimentId) ?? null));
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
  const select = useCallback((requested: Selection, settingToShow: string | null = null) => {
    navigate();
    const current = openRef.current;
    const closesQuickLook = !requested && onlyLookedAt(current.selection);
    const next = closesQuickLook ? current.page : requested;
    const nextPage = onlyLookedAt(next) ? current.page : next;
    setOpen({ selection: next, page: nextPage, setting: settingToShow });
  }, []);

  return { selection, page, setting, select };
}

export type BuilderPanels = ReturnType<typeof useBuilderPanels>;
