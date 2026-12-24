// What's selected in the builder, and which of its panels are open
import { useCallback, useEffect, useRef, useState } from "react";
import { hashParams, navigate, setHash } from "../app/nav";
import { onlyLookedAt, selectionFromHash, selectionHashItem } from "./selection";
import type { Selection } from "./selection";

// What's open when the URL doesn't say
const FIRST_SELECTION: Selection = { kind: "scene", part: "robot" };

export function useBuilderPanels(experimentId: string) {
  const [selection, setSelection] = useState<Selection>(() => selectionFromHash(experimentId) ?? FIRST_SELECTION);
  // You can close the inspector to make room for the 3D view. Selecting something opens it again.
  const [inspectorOpen, setInspectorOpen] = useState(true);
  // True when you've expanded the 3D view, to keep it large while editing other settings
  const [pinned, setPinned] = useState(false);
  // Changing the selection shrinks the expanded 3D view
  useEffect(() => setPinned(false), [selection]);
  // True once you ask for the page's settings. On a narrow screen the inspector covers the
  // table, so it only opens when asked.
  const [settingsAsked, setSettingsAsked] = useState(false);
  // A phone shows one column at a time. True while that column is the outline.
  const [showOutline, setShowOutline] = useState(false);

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
      setSelection(selectionFromHash(experimentId) ?? FIRST_SELECTION);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [experimentId]);

  // The callbacks and key handlers below read the newest selection from this ref
  const selectionRef = useRef(selection);
  selectionRef.current = selection;
  // Clicking a link or site is usually a quick look. Remember what was open before, and go back
  // to it when the link or site is closed.
  const beforeQuickLook = useRef<Selection>(null);

  /** Open something in the inspector. Null closes a quick look, or else clears the selection. */
  const select = useCallback((requested: Selection) => {
    navigate();
    const startsQuickLook = onlyLookedAt(requested);
    const inQuickLook = onlyLookedAt(selectionRef.current);
    let next = requested;
    if (!requested && inQuickLook && beforeQuickLook.current) next = beforeQuickLook.current;

    if (!startsQuickLook) beforeQuickLook.current = null;
    else if (!inQuickLook) beforeQuickLook.current = selectionRef.current;

    setSelection(next);
    setSettingsAsked(false);
    setShowOutline(false);
    if (next) setInspectorOpen(true);
  }, []);

  /** Close the inspector, or go back from a quick look to what was open before it. */
  const closeInspector = useCallback(() => {
    const inQuickLook = onlyLookedAt(selectionRef.current);
    if (inQuickLook && beforeQuickLook.current) select(null);
    else setInspectorOpen(false);
  }, [select]);

  /** Go back from an item to its manager, or close the inspector. */
  const goBack = useCallback(() => {
    const current = selectionRef.current;
    if (current?.kind === "manager" && current.item) {
      setSelection({ kind: "manager", id: current.id });
      setSettingsAsked(false);
    } else {
      closeInspector();
    }
  }, [closeInspector]);

  /** Open the selected manager's own settings in the inspector. */
  const showSettings = () => {
    if (selection?.kind !== "manager") return;
    select({ kind: "manager", id: selection.id });
    setSettingsAsked(true);
  };
  /** Open an item or joint of the selected manager, or the manager's own settings for null. */
  const selectItem = (item: string | null) => {
    if (item && selection?.kind === "manager") select({ kind: "manager", id: selection.id, item });
    else showSettings();
  };
  /** On a phone, go back from an item to its manager's settings, and from those to the table. */
  const backToTable = () => {
    if (selection?.kind === "manager" && selection.item) select({ kind: "manager", id: selection.id });
    else setSettingsAsked(false);
  };

  return {
    selection,
    select,
    selectItem,
    showSettings,
    settingsAsked,
    goBack,
    backToTable,
    inspectorOpen,
    closeInspector,
    pinned,
    setPinned,
    showOutline,
    setShowOutline,
  };
}

export type BuilderPanels = ReturnType<typeof useBuilderPanels>;
