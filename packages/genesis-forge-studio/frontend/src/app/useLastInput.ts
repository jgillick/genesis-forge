import { useEffect, useRef } from "react";

const INPUTS = ["pointermove", "pointerdown", "wheel", "keydown"];

/**
 * When the person last used the mouse or keyboard on the page, or opened it. The page can stay in
 * front, with the focus, long after they've left the computer.
 */
export function useLastInput() {
  const lastInput = useRef(0);
  useEffect(() => {
    const onInput = () => {
      lastInput.current = Date.now();
    };
    onInput();
    // Capturing, since parts of the page stop some of these events from bubbling
    const options = { capture: true, passive: true };
    const events = [...INPUTS, "focus"];
    for (const name of events) window.addEventListener(name, onInput, options);
    return () => {
      for (const name of events) window.removeEventListener(name, onInput, options);
    };
  }, []);
  return lastInput;
}
