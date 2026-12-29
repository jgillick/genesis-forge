import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import { REFRESH_MS } from "./refresh";
import { useLifetime } from "./useLifetime";
import { AWAY_MS } from "./usePageCheckIn";
import type { UnsavedEdits } from "./useUnsavedEdits";

const TRAINING = { training: true, closing_stops_training: true, others_have_edits: false, alerts: true };
const IDLE = { training: false, closing_stops_training: false, others_have_edits: false, alerts: true };

const SHOWN_RUNS = "specs/walk.json";

const edits = (confirmLeave = true): UnsavedEdits => ({
  hasEdits: { current: false },
  setHasEdits: vi.fn(),
  confirmLeave: () => confirmLeave,
});

const renderLifetime = (confirmLeave?: boolean) => {
  const unsaved = edits(confirmLeave);
  return renderHook((shownRuns: string | null) => useLifetime(unsaved, shownRuns, onError), {
    initialProps: SHOWN_RUNS as string | null,
  });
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

it("tells the server which runs you're looking at, as soon as you leave", async () => {
  const checkIn = vi.spyOn(api, "checkIn").mockResolvedValue(TRAINING);
  const hasFocus = vi.spyOn(document, "hasFocus").mockReturnValue(true);
  renderLifetime();
  const lastWatching = () => checkIn.mock.lastCall?.[2];
  await waitFor(() => expect(lastWatching()).toBe("specs/walk.json"));
  hasFocus.mockReturnValue(false);
  await act(async () => window.dispatchEvent(new Event("blur")));
  expect(lastWatching()).toBeNull();
});

it("tells the server as soon as you open something else", async () => {
  const checkIn = vi.spyOn(api, "checkIn").mockResolvedValue(TRAINING);
  vi.spyOn(document, "hasFocus").mockReturnValue(true);
  const { rerender } = renderLifetime();
  await waitFor(() => expect(checkIn).toHaveBeenCalledOnce());
  await act(async () => rerender(null));
  expect(checkIn).toHaveBeenCalledTimes(2);
  expect(checkIn.mock.lastCall?.[2]).toBeNull();
});

it("knows when you've left the computer with the page in front", async () => {
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval", "Date"] });
  const checkIn = vi.spyOn(api, "checkIn").mockResolvedValue(TRAINING);
  vi.spyOn(document, "hasFocus").mockReturnValue(true);
  renderLifetime();
  const lastWatching = () => checkIn.mock.lastCall?.[2];
  await act(() => vi.advanceTimersByTimeAsync(AWAY_MS - REFRESH_MS));
  expect(lastWatching()).toBe(SHOWN_RUNS);
  await act(() => vi.advanceTimersByTimeAsync(REFRESH_MS));
  expect(lastWatching()).toBeNull();
  window.dispatchEvent(new Event("pointermove"));
  await act(() => vi.advanceTimersByTimeAsync(REFRESH_MS));
  expect(lastWatching()).toBe(SHOWN_RUNS);
});

it("turns the alerts off", async () => {
  vi.spyOn(api, "checkIn").mockResolvedValue(IDLE);
  const setAlerts = vi.spyOn(api, "setAlerts").mockResolvedValue({});
  const { result } = renderLifetime();
  vi.spyOn(api, "checkIn").mockResolvedValue({ ...IDLE, alerts: false });
  await act(() => result.current.setAlerts(false));
  expect(setAlerts).toHaveBeenCalledWith(false);
  expect(result.current.alerts).toBe(false);
});
