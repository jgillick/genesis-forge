import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { api } from "./api";
import { Dialog } from "./Dialog";
import { ErrorBoundary } from "./ErrorBoundary";
import { RenameInput } from "../forms/RenameInput";
import { TrustBanner } from "../app/TrustBanner";

it("shows an error in place of what couldn't be drawn", () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  // Otherwise jsdom prints the error too
  const stayQuiet = (event: Event) => event.preventDefault();
  window.addEventListener("error", stayQuiet);
  let broken = true;
  const Part = () => {
    if (broken) throw new Error("no such robot");
    return <p>The robot</p>;
  };
  render(
    <ErrorBoundary>
      <Part />
    </ErrorBoundary>,
  );
  expect(screen.getByRole("alert").textContent).toContain("no such robot");
  broken = false;
  fireEvent.click(screen.getByText("Try again"));
  expect(screen.getByText("The robot")).toBeTruthy();
  window.removeEventListener("error", stayQuiet);
});

it("closes a dialog with Esc, or a click outside it", () => {
  const onClose = vi.fn();
  render(
    <Dialog label="JSON" className="json-view" onClose={onClose} closeOnBackdrop>
      <p>Inside</p>
    </Dialog>,
  );
  const dialog = screen.getByRole("dialog");
  fireEvent.mouseDown(screen.getByText("Inside"));
  expect(onClose).not.toHaveBeenCalled();
  fireEvent.mouseDown(dialog);
  // What the browser sends for Esc
  fireEvent(dialog, new Event("cancel", { cancelable: true }));
  expect(onClose).toHaveBeenCalledTimes(2);
});

it("trusts the workspace it asked about", async () => {
  const trusted = { workspace: "/a", needs_trust: false, recent: [] };
  const trust = vi.spyOn(api, "trustWorkspace").mockResolvedValue(trusted);
  const onTrusted = vi.fn();
  render(<TrustBanner workspace="/a" onTrusted={onTrusted} />);
  fireEvent.click(screen.getByText("Trust"));
  await waitFor(() => expect(onTrusted).toHaveBeenCalledWith(trusted));
  expect(trust).toHaveBeenCalledWith("/a");
});

it("says why a name was refused, and goes back to the old one", () => {
  render(<RenameInput value="height" onRename={() => "'weight' is already taken."} />);
  const field = screen.getByRole<HTMLInputElement>("textbox");
  fireEvent.change(field, { target: { value: "weight" } });
  fireEvent.blur(field);
  expect(screen.getByText(/already taken/)).toBeTruthy();
  expect(field.value).toBe("height");
});
