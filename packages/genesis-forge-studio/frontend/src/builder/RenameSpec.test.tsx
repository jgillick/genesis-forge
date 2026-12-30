import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { SpecData } from "../shared/api";
import { BuilderContext } from "./BuilderContext";
import type { BuilderContextValue } from "./BuilderContext";
import { RenameSpec } from "./RenameSpec";

function openRename() {
  const spec = { name: "Go2" } as SpecData;
  const edit = vi.fn((change: (draft: SpecData) => void) => change(spec));
  const onClose = vi.fn();
  render(
    <BuilderContext.Provider value={{ spec, edit } as unknown as BuilderContextValue}>
      <RenameSpec onClose={onClose} />
    </BuilderContext.Provider>,
  );
  const submit = (name: string) => {
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: name } });
    fireEvent.click(screen.getByText("Rename"));
  };
  return { spec, edit, onClose, submit };
}

it("renames the spec", () => {
  const { spec, onClose, submit } = openRename();
  submit(" Go2 trot ");
  expect(spec.name).toBe("Go2 trot");
  expect(onClose).toHaveBeenCalledOnce();
});

it("makes no edit when the name is the same", () => {
  const { edit, onClose, submit } = openRename();
  submit("Go2 ");
  expect(edit).not.toHaveBeenCalled();
  expect(onClose).toHaveBeenCalledOnce();
});

it("needs a name", () => {
  const { edit, onClose, submit } = openRename();
  submit("  ");
  expect(edit).not.toHaveBeenCalled();
  expect(onClose).not.toHaveBeenCalled();
});
