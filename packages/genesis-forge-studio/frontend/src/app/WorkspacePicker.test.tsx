import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { WorkspaceInfo } from "../shared/api";
import { WorkspacePicker } from "./WorkspacePicker";

const info = { recent: ["/robots/go2"] } as WorkspaceInfo;

beforeEach(() => {
  vi.spyOn(api, "folders").mockResolvedValue({ path: "/robots", home: "/", parent: "/", folders: ["go2"] });
});

it("only shows folders on the page when the system's dialog can't open", async () => {
  vi.spyOn(api, "chooseFolder").mockRejectedValue(new Error("there's no display"));
  render(<WorkspacePicker info={info} onOpened={vi.fn()} onCancel={vi.fn()} />);
  expect(screen.queryByLabelText("Folder")).toBeNull();
  fireEvent.click(screen.getByText("Choose a folder…"));
  expect(await screen.findByLabelText("Folder")).toBeTruthy();
});

it("closes with the X, once there's a workspace to go back to", () => {
  const onCancel = vi.fn();
  const { rerender } = render(<WorkspacePicker info={info} onOpened={vi.fn()} onCancel={onCancel} />);
  fireEvent.click(screen.getByLabelText("Close"));
  expect(onCancel).toHaveBeenCalledOnce();
  rerender(<WorkspacePicker info={info} onOpened={vi.fn()} />);
  expect(screen.queryByLabelText("Close")).toBeNull();
});
