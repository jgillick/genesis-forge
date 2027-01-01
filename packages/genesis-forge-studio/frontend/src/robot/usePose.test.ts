import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { RobotPose } from "../shared/api";
import type { RobotSection } from "./pose";
import { usePose } from "./usePose";

const robot = { morph: "URDF", file: "go2.urdf" } as RobotSection;
const startingPose = JSON.stringify({ knee: -1.5 });

afterEach(() => vi.restoreAllMocks());

it("says it's posing until Genesis answers", async () => {
  let answer = (_pose: RobotPose) => {};
  vi.spyOn(api, "pose").mockReturnValue(new Promise((resolve) => (answer = resolve)));
  const joints = { knee: -1.5 };
  const { result } = renderHook(() => usePose("spec", robot, joints, startingPose, true));
  expect(result.current.isPosing).toBe(true);
  await act(async () => answer({ links: [], lowest: null }));
  expect(result.current.isPosing).toBe(false);
});

it("stops posing when Genesis can't pose the robot", async () => {
  vi.spyOn(api, "pose").mockRejectedValue(new Error("no such joint"));
  const joints = { knee: -1.5 };
  const { result } = renderHook(() => usePose("spec", robot, joints, startingPose, true));
  await waitFor(() => expect(result.current.error).toBe("no such joint"));
  expect(result.current.isPosing).toBe(false);
});

it("only asks the server to save the starting pose", async () => {
  const pose = vi.spyOn(api, "pose").mockResolvedValue({ links: [], lowest: null });
  const { rerender } = renderHook(({ joints }) => usePose("spec", robot, joints, startingPose, true), {
    initialProps: { joints: { knee: -1.5 } },
  });
  await waitFor(() => expect(pose).toHaveBeenLastCalledWith("spec", robot, { knee: -1.5 }, true));
  rerender({ joints: { knee: -1 } });
  await waitFor(() => expect(pose).toHaveBeenLastCalledWith("spec", robot, { knee: -1 }, false));
});
