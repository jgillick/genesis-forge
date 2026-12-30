import { act, renderHook, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { Experiment, WorkspaceInfo } from "../shared/api";
import { rememberExperiment } from "./lastExperiment";
import { useExperiments } from "./useExperiments";

afterEach(() => {
  localStorage.clear();
  vi.restoreAllMocks();
});

const listing = (...names: string[]) => ({
  workspace: "/work",
  experiments: names.map((name) => ({ id: `spec:${name}`, kind: "spec", name }) as Experiment),
  examples: [],
});

/** The experiment that's open once a workspace with "first" and "second" loads. */
async function openedExperiment(inUrl?: string) {
  vi.spyOn(api, "experiments").mockResolvedValue(listing("first", "second"));
  const info = { workspace: "/work" } as WorkspaceInfo;
  const onError = vi.fn();
  const { result } = renderHook(() => {
    const [openId, setOpenId] = useState(inUrl);
    return { openId, ...useExperiments(info, setOpenId, onError) };
  });
  await waitFor(() => expect(result.current.loaded).toBe(true));
  await act(async () => {});
  return result.current.openId;
}

it("opens the experiment that was open last", async () => {
  rememberExperiment("/work", "spec:second");
  expect(await openedExperiment()).toBe("spec:second");
});

it("opens the one in the URL before the last one", async () => {
  rememberExperiment("/work", "spec:second");
  expect(await openedExperiment("spec:first")).toBe("spec:first");
});

it("opens the first one if the last one is gone, or is from another workspace", async () => {
  rememberExperiment("/work", "spec:deleted");
  rememberExperiment("/other", "spec:second");
  expect(await openedExperiment()).toBe("spec:first");
});
