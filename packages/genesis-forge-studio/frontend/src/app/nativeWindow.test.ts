import { renderHook } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { useNativeReload } from "./nativeWindow";

it("reloads from the window's menu, unless you'd rather keep your edits", () => {
  const reload = vi.fn();
  vi.stubGlobal("location", { reload });
  const confirmLeave = vi.fn(() => false);
  const { unmount } = renderHook(() => useNativeReload(confirmLeave));
  window.studioAskToReload?.();
  expect(reload).not.toHaveBeenCalled();
  confirmLeave.mockReturnValue(true);
  window.studioAskToReload?.();
  expect(reload).toHaveBeenCalledOnce();
  unmount();
  expect(window.studioAskToReload).toBeUndefined();
  vi.unstubAllGlobals();
});
