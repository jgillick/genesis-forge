import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import { useLifetime } from "./useLifetime";
import type { UnsavedEdits } from "./useUnsavedEdits";

const TRAINING = { training: true, closing_stops_training: true };
const IDLE = { training: false, closing_stops_training: false };

const edits = (confirmLeave = true): UnsavedEdits => ({
  hasEdits: { current: false },
  setHasEdits: vi.fn(),
  confirmLeave: () => confirmLeave,
});

const beforeUnload = () => {
  const event = new Event("beforeunload", { cancelable: true });
  act(() => {
    window.dispatchEvent(event);
  });
  return event;
};

const onError = vi.fn();
beforeEach(() => {
  vi.spyOn(window, "close").mockImplementation(() => undefined);
});

it("asks before closing the window stops a run, and shows its own dialog if you stay", async () => {
  vi.spyOn(api, "checkIn").mockResolvedValue(TRAINING);
  const { result } = renderHook(() => useLifetime(edits(), onError));
  await waitFor(() => expect(result.current.closingStopsTraining).toBe(true));
  expect(beforeUnload().defaultPrevented).toBe(true);
  await waitFor(() => expect(result.current.asking).toBe(true));
});

it("lets the window close when that stops nothing", async () => {
  const checkIn = vi.spyOn(api, "checkIn").mockResolvedValue({ ...TRAINING, closing_stops_training: false });
  renderHook(() => useLifetime(edits(), onError));
  await waitFor(() => expect(checkIn).toHaveBeenCalled());
  expect(beforeUnload().defaultPrevented).toBe(false);
});

it("doesn't claim to have warned you when the browser couldn't ask", async () => {
  vi.spyOn(api, "checkIn").mockResolvedValue(TRAINING);
  const sayClosed = vi.spyOn(api, "sayClosed").mockImplementation(() => undefined);
  const { result } = renderHook(() => useLifetime(edits(), onError));
  await waitFor(() => expect(result.current.closingStopsTraining).toBe(true));
  // jsdom has no user activation, like a page nobody has clicked in
  window.dispatchEvent(new Event("pagehide"));
  expect(sayClosed).toHaveBeenLastCalledWith(expect.any(String), false);
  vi.stubGlobal("navigator", { userActivation: { hasBeenActive: true } });
  window.dispatchEvent(new Event("pagehide"));
  expect(sayClosed).toHaveBeenLastCalledWith(expect.any(String), true);
  vi.unstubAllGlobals();
});

it("asks before quitting while a run is training", async () => {
  vi.spyOn(api, "checkIn").mockResolvedValue(TRAINING);
  const quit = vi.spyOn(api, "quit").mockResolvedValue({});
  const { result } = renderHook(() => useLifetime(edits(), onError));
  await waitFor(() => expect(result.current.closingStopsTraining).toBe(true));
  act(() => result.current.askToQuit());
  expect(result.current.asking).toBe(true);
  expect(quit).not.toHaveBeenCalled();
  await act(() => result.current.quit());
  expect(quit).toHaveBeenCalled();
  expect(result.current.stopped).toBe(true);
});

it("doesn't quit when you'd rather keep your unsaved edits", async () => {
  vi.spyOn(api, "checkIn").mockResolvedValue(IDLE);
  const quit = vi.spyOn(api, "quit").mockResolvedValue({});
  const { result } = renderHook(() => useLifetime(edits(false), onError));
  await act(async () => result.current.askToQuit());
  expect(quit).not.toHaveBeenCalled();
  expect(result.current.stopped).toBe(false);
});
