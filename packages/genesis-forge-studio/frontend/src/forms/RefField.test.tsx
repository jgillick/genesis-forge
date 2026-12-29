import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { RefTarget } from "../shared/refs";
import { RefField } from "./RefField";
import { FormContext } from "./formContext";

const threshold = { required: false, schema: { type: "number" as const }, default: 0.0025 };
const targets: RefTarget[] = [
  { id: "robot", kinds: ["RigidEntity"] },
  { id: "curriculum.cfg.terrain", kinds: ["MdpFn"], label: "curriculum › terrain" },
  { id: "curriculum.cfg.terrain.subterrain", kinds: ["method"], label: "curriculum › terrain › subterrain" },
  { id: "velocity.when_moving", kinds: ["condition"], params: { threshold } },
  { id: "velocity.when_stopped", kinds: ["condition"], params: { threshold } },
  { id: "camera.when_seen", kinds: ["condition"], params: {} },
];
const open = vi.fn();

const renderField = (allowed: string[], ref: string | null = null, args?: Record<string, unknown>) => {
  const onChange = vi.fn();
  render(
    <FormContext.Provider value={{ registry: null, targets, problems: [], managers: [], open }}>
      <RefField
        allowed={allowed}
        value={ref === null ? null : { $ref: ref, ...(args && { args }) }}
        onChange={onChange}
        path="managers[0] (rewards).cfg.still.when"
      />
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

it("sets a condition's arguments, and leaves out args without any", () => {
  const onChange = renderField(["condition"], "velocity.when_moving", { threshold: 0.1 });
  fireEvent.click(screen.getByRole("button", { name: "Set Threshold back to the default" }));
  expect(onChange).toHaveBeenLastCalledWith({ $ref: "velocity.when_moving" });
});

it("keeps the arguments that another condition also takes", () => {
  const onChange = renderField(["condition"], "velocity.when_moving", { threshold: 0.1 });
  const [picker] = screen.getAllByRole("combobox");
  fireEvent.change(picker, { target: { value: "velocity.when_stopped" } });
  expect(onChange).toHaveBeenLastCalledWith({ $ref: "velocity.when_stopped", args: { threshold: 0.1 } });
  fireEvent.change(picker, { target: { value: "camera.when_seen" } });
  expect(onChange).toHaveBeenLastCalledWith({ $ref: "camera.when_seen" });
});
