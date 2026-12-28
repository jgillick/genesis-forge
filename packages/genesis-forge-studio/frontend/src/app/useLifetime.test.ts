import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import { REFRESH_MS } from "./refresh";
import { useLifetime } from "./useLifetime";
import type { UnsavedEdits } from "./useUnsavedEdits";

const TRAINING = { training: true, closing_stops_training: true, others_have_edits: false };
const IDLE = { training: false, closing_stops_training: false, others_have_edits: false };

const edits = (confirmLeave = true): UnsavedEdits => ({
  hasEdits: { current: false },
  setHasEdits: vi.fn(),
  confirmLeave: () => confirmLeave,
});

const renderLifetime = (confirmLeave?: boolean) => {
  const unsaved = edits(confirmLeave);
  return renderHook(() => useLifetime(unsaved, onError));
};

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
  const { result } = renderLifetime();
  await waitFor(() => expect(result.current.closingStopsTraining).toBe(true));
  expect(beforeUnload().defaultPrevented).toBe(true);
  await waitFor(() => expect(result.current.asking).toBe(true));
});

it("lets the window close when that stops nothing", async () => {
  const checkIn = vi.spyOn(api, "checkIn").mockResolvedValue({ ...TRAINING, closing_stops_training: false });
  renderLifetime();
  await waitFor(() => expect(checkIn).toHaveBeenCalled());
  expect(beforeUnload().defaultPrevented).toBe(false);
});

it("doesn't claim to have warned you when the browser couldn't ask", async () => {
  vi.spyOn(api, "checkIn").mockResolvedValue(TRAINING);
  const sayClosed = vi.spyOn(api, "sayClosed").mockImplementation(() => undefined);
  const { result } = renderLifetime();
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
  const { result } = renderLifetime();
  await waitFor(() => expect(result.current.closingStopsTraining).toBe(true));
  await act(() => result.current.askToQuit());
  expect(result.current.asking).toBe(true);
  expect(quit).not.toHaveBeenCalled();
  await act(() => result.current.quit());
  expect(quit).toHaveBeenCalled();
  expect(result.current.stopped).toBe(true);
});

it("doesn't quit when you'd rather keep your unsaved edits", async () => {
  vi.spyOn(api, "checkIn").mockResolvedValue(IDLE);
  const quit = vi.spyOn(api, "quit").mockResolvedValue({});
  const { result } = renderLifetime(false);
  await act(async () => result.current.askToQuit());
  expect(quit).not.toHaveBeenCalled();
  expect(result.current.stopped).toBe(false);
});

it("asks about a run that started since the last check-in", async () => {
  const checkIn = vi.spyOn(api, "checkIn").mockResolvedValueOnce(IDLE);
  const quit = vi.spyOn(api, "quit").mockResolvedValue({});
  const { result } = renderLifetime();
  await waitFor(() => expect(checkIn).toHaveBeenCalled());
  checkIn.mockResolvedValue(TRAINING);
  await act(() => result.current.askToQuit());
  expect(result.current.asking).toBe(true);
  expect(quit).not.toHaveBeenCalled();
});

it("closes the window after quitting without another warning", async () => {
  vi.spyOn(api, "checkIn").mockResolvedValue(TRAINING);
  vi.spyOn(api, "quit").mockResolvedValue({});
  const { result } = renderLifetime();
  await waitFor(() => expect(result.current.closingStopsTraining).toBe(true));
  const wasStopped: boolean[] = [];
  const close = vi.spyOn(window, "close").mockImplementation(() => {
    const event = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(event);
    wasStopped.push(event.defaultPrevented);
  });
  await act(() => result.current.quit());
  expect(close).toHaveBeenCalledOnce();
  expect(wasStopped).toEqual([false]);
});

it("asks before quitting loses another window's edits", async () => {
  vi.spyOn(api, "checkIn").mockResolvedValue({ ...IDLE, others_have_edits: true });
  const quit = vi.spyOn(api, "quit").mockResolvedValue({});
  const ask = vi.spyOn(window, "confirm").mockReturnValue(false);
  const { result } = renderLifetime();
  await act(() => result.current.askToQuit());
  expect(quit).not.toHaveBeenCalled();
  ask.mockReturnValue(true);
  await act(() => result.current.askToQuit());
  expect(quit).toHaveBeenCalled();
});

it("says when the studio is gone, and when it's back", async () => {
  // React waits on the other timers
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
  const checkIn = vi.spyOn(api, "checkIn").mockResolvedValue(TRAINING);
  const { result } = renderLifetime();
  await act(() => vi.advanceTimersByTimeAsync(0));
  checkIn.mockRejectedValue(new Error("no reply"));
  await act(() => vi.advanceTimersByTimeAsync(REFRESH_MS));
  expect(result.current.isAnswering).toBe(true);
  await act(() => vi.advanceTimersByTimeAsync(REFRESH_MS * 2));
  expect(result.current.isAnswering).toBe(false);
  // There's no run left to warn about
  expect(beforeUnload().defaultPrevented).toBe(false);
  checkIn.mockResolvedValue(TRAINING);
  await act(() => vi.advanceTimersByTimeAsync(REFRESH_MS));
  expect(result.current.isAnswering).toBe(true);
});

it("closes the native window once the server knows", async () => {
  const close = vi.fn();
  vi.stubGlobal("pywebview", { api: { close } });
  vi.spyOn(api, "checkIn").mockResolvedValue(IDLE);
  const sayClosed = vi.spyOn(api, "sayClosedAndWait").mockRejectedValue(new Error("no reply"));
  const { unmount } = renderLifetime();
  await act(async () => window.studioAskToClose?.());
  expect(sayClosed).toHaveBeenCalledOnce();
  expect(close).toHaveBeenCalledOnce();
  unmount();
  expect(window.studioAskToClose).toBeUndefined();
  vi.unstubAllGlobals();
});

it("asks before closing the native window stops a run or loses edits", async () => {
  const close = vi.fn();
  vi.stubGlobal("pywebview", { api: { close } });
  const checkIn = vi.spyOn(api, "checkIn").mockResolvedValue(IDLE);
  const { result, unmount } = renderLifetime(false);
  await waitFor(() => expect(checkIn).toHaveBeenCalled());
  await act(async () => window.studioAskToClose?.());
  expect(result.current.asking).toBe(false);
  unmount();

  checkIn.mockResolvedValue(TRAINING);
  const training = renderLifetime();
  await waitFor(() => expect(training.result.current.closingStopsTraining).toBe(true));
  await act(async () => window.studioAskToClose?.());
  expect(training.result.current.asking).toBe(true);
  expect(close).not.toHaveBeenCalled();
  vi.unstubAllGlobals();
});

it("asks before closing the native window stops a run that just started", async () => {
  const close = vi.fn();
  vi.stubGlobal("pywebview", { api: { close } });
  const checkIn = vi.spyOn(api, "checkIn").mockResolvedValue(IDLE);
  const { result } = renderLifetime();
  await waitFor(() => expect(checkIn).toHaveBeenCalled());
  checkIn.mockResolvedValue(TRAINING);
  await act(async () => window.studioAskToClose?.());
  expect(result.current.asking).toBe(true);
  expect(close).not.toHaveBeenCalled();
  vi.unstubAllGlobals();
});
