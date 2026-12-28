// The studio's own window, which isn't a browser's. genesis_forge_studio/native_window.py has the other half.
import { useEffect } from "react";

declare global {
  interface Window {
    /** Added by the native window */
    pywebview?: { api: { close: () => Promise<void> } };
    /** Called by the native window when someone closes it, which then waits for `closeWindow` */
    studioAskToClose?: () => void;
  }
}

/** Close the window without asking. The browser ignores this in a tab. */
export function closeWindow() {
  if (window.pywebview) void window.pywebview.api.close();
  else window.close();
}

/** Has the native window call `onClose` when someone closes it, since it has no `beforeunload`. */
export function useNativeClose(onClose: () => void) {
  useEffect(() => {
    window.studioAskToClose = onClose;
    return () => {
      delete window.studioAskToClose;
    };
  }, [onClose]);
}
