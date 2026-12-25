import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { RefTarget } from "../shared/refs";
import { RefField } from "./RefField";
import { FormContext } from "./formContext";

const targets: RefTarget[] = [
  { id: "robot", kinds: ["RigidEntity"] },
  { id: "curriculum.cfg.terrain", kinds: ["MdpFn"], label: "curriculum › terrain" },
  { id: "curriculum.cfg.terrain.subterrain", kinds: ["method"], label: "curriculum › terrain › subterrain" },
];
const open = vi.fn();

const renderField = (allowed: string[], ref: string | null = null) => {
  const onChange = vi.fn();
  render(
    <FormContext.Provider value={{ registry: null, targets, problems: [], managers: [], open }}>
      <RefField allowed={allowed} value={ref === null ? null : { $ref: ref }} onChange={onChange} />
    </FormContext.Provider>,
  );
  return onChange;
};
const choices = () => screen.getAllByRole<HTMLOptionElement>("option").map((option) => option.value);

it("offers only what fits", () => {
  const onChange = renderField(["method"]);
  expect(choices()).toEqual(["", "curriculum.cfg.terrain.subterrain"]);
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "curriculum.cfg.terrain.subterrain" } });
  expect(onChange).toHaveBeenCalledWith({ $ref: "curriculum.cfg.terrain.subterrain" });
});

it("offers functions where a function goes", () => {
  renderField(["MdpFn"]);
  expect(choices()).toEqual(["", "curriculum.cfg.terrain"]);
});

it("goes to the function that a method belongs to", () => {
  renderField(["method"], "curriculum.cfg.terrain.subterrain");
  fireEvent.click(screen.getByRole("button"));
  expect(open).toHaveBeenCalledWith("curriculum.cfg.terrain.subterrain");
});

it("says when what it points to is gone", () => {
  renderField(["MdpFn"], "rewards.cfg.gone");
  expect(screen.queryByText("rewards.cfg.gone (missing)")).toBeTruthy();
  expect(screen.queryByRole("button")).toBeNull();
});
