import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent as ReactPointerEvent } from "react";
import { rowsInSameList } from "./reorder";
import type { SpecRow } from "./specRows";

// How close to the list's edge the pointer has to be for the list to scroll, and by how much each frame
const SCROLL_EDGE_PX = 48;
const SCROLL_STEP_PX = 9;

/** The element that scrolls a list, or null if it all fits. */
function scrollerOf(list: HTMLElement): HTMLElement | null {
  for (let element = list.parentElement; element; element = element.parentElement) {
    const canScroll = ["auto", "scroll"].includes(getComputedStyle(element).overflowY);
    if (canScroll && element.scrollHeight > element.clientHeight) return element;
  }
  return null;
}

/** Scroll while the pointer is near the top or bottom, so you can drag to a row that's out of view. */
function scrollNearEdge(scroller: HTMLElement, pointerY: number) {
  const { top, bottom } = scroller.getBoundingClientRect();
  if (pointerY < top + SCROLL_EDGE_PX) scroller.scrollTop -= SCROLL_STEP_PX;
  else if (pointerY > bottom - SCROLL_EDGE_PX) scroller.scrollTop += SCROLL_STEP_PX;
}

/** How many rows the pointer is below. That's the index of the row that a dropped one goes in front of. */
function gapAt(list: HTMLElement, pointerY: number): number {
  const isAbovePointer = (row: Element) => {
    const headHeight = row.querySelector(".part-row-head")?.getBoundingClientRect().height ?? 0;
    return row.getBoundingClientRect().top + headHeight / 2 < pointerY;
  };
  return Array.from(list.children).filter(isAbovePointer).length;
}

/**
 * Reorders a list's rows, by dragging a row's handle or pressing the arrow keys on it.
 *
 * @param onMove Moves a row in front of another one, or to the end when that's null.
 */
export function useRowDrag(rows: SpecRow[], onMove: (row: SpecRow, before: SpecRow | null) => void) {
  const list = useRef<HTMLDivElement>(null);
  const [draggedKey, setDraggedKey] = useState<string | null>(null);
  // The index of the row that the dragged one would go in front of
  const [gap, setGap] = useState<number | null>(null);
  const stopDrag = useRef(() => {});
  useEffect(() => () => stopDrag.current(), []);

  /** The first and last places a row can go, which are the ends of its own list. */
  const gapsFor = (row: SpecRow) => {
    const sameList = rowsInSameList(row, rows);
    return { first: rows.indexOf(sameList[0]), last: rows.indexOf(sameList[sameList.length - 1]) + 1 };
  };

  const move = (row: SpecRow, to: number) => {
    const { first, last } = gapsFor(row);
    const from = rows.indexOf(row);
    const staysInPlace = to === from || to === from + 1;
    if (staysInPlace || to < first || to > last) return;
    // The row at the last place is already in another list
    onMove(row, to === last ? null : rows[to]);
  };

  const startDrag = (event: ReactPointerEvent, row: SpecRow) => {
    const element = list.current;
    if (event.button !== 0 || !element) return;
    // Or the drag selects text
    event.preventDefault();
    const scroller = scrollerOf(element);
    const listeners = new AbortController();
    const { signal } = listeners;
    let pointerY = event.clientY;
    let frame = 0;

    const { first, last } = gapsFor(row);
    const findGap = () => Math.min(last, Math.max(first, gapAt(element, pointerY)));
    const followPointer = () => {
      if (scroller) scrollNearEdge(scroller, pointerY);
      setGap(findGap());
      frame = requestAnimationFrame(followPointer);
    };
    const stop = () => {
      listeners.abort();
      cancelAnimationFrame(frame);
      setDraggedKey(null);
      setGap(null);
    };
    const drop = (up: PointerEvent) => {
      pointerY = up.clientY;
      stop();
      move(row, findGap());
    };
    const cancelOnEscape = (key: globalThis.KeyboardEvent) => {
      if (key.key !== "Escape") return;
      // Or it closes the panel as well
      key.stopImmediatePropagation();
      stop();
    };

    window.addEventListener("pointermove", (moved) => (pointerY = moved.clientY), { signal });
    window.addEventListener("pointerup", drop, { signal });
    window.addEventListener("pointercancel", stop, { signal });
    window.addEventListener("keydown", cancelOnEscape, { signal, capture: true });
    stopDrag.current = stop;
    setDraggedKey(row.key);
    followPointer();
  };

  const moveWithKeys = (event: KeyboardEvent, row: SpecRow) => {
    const from = rows.indexOf(row);
    // Below the next row is in front of the one after it
    const to = { ArrowUp: from - 1, ArrowDown: from + 2 }[event.key];
    if (to === undefined) return;
    // Or the panel scrolls
    event.preventDefault();
    move(row, to);
  };

  return { list, draggedKey, gap, startDrag, moveWithKeys };
}
