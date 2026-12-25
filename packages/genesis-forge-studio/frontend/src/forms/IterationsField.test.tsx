import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { expect, it } from "vitest";
import type { Schema } from "../shared/api";
import { IterationsField } from "./IterationsField";

const number: Schema = { type: "number" };
let current: unknown;

/** The field, with the values it's given, which it can change. */
function Field({ initial }: { initial: Record<string, unknown> }) {
  const [value, setValue] = useState<unknown>(initial);
  current = value;
  return <IterationsField item={number} value={value} onChange={setValue} path="iterations" />;
}

const iterationInput = (iteration: string) => screen.getByLabelText<HTMLInputElement>(`Iteration ${iteration}`);
const changeIteration = (from: string, to: string) => {
  fireEvent.change(iterationInput(from), { target: { value: to } });
  fireEvent.blur(iterationInput(from));
};
const add = () => fireEvent.click(screen.getByText("+ Add an iteration"));

it("adds rows after the last one, with its value", () => {
  render(<Field initial={{}} />);
  add();
  expect(Object.keys(current as object)).toEqual(["0"]);
  fireEvent.change(screen.getByLabelText("Value from iteration 0"), { target: { value: "2.5" } });
  add();
  expect(current).toEqual({ "0": 2.5, "100": 2.5 });
});

it("sorts the rows by their iterations, and removes them", () => {
  render(<Field initial={{ "0": 1, "100": 2 }} />);
  changeIteration("0", "200");
  expect(Object.entries(current as object)).toEqual([
    ["100", 2],
    ["200", 1],
  ]);
  fireEvent.click(screen.getByLabelText("Remove iteration 100"));
  expect(current).toEqual({ "200": 1 });
});

it.each([
  ["soon", "An iteration is a whole number, 0 or more."],
  ["-1", "An iteration is a whole number, 0 or more."],
  ["100", "'100' is already here."],
])("refuses %s", (typed, reason) => {
  render(<Field initial={{ "0": 1, "100": 2 }} />);
  changeIteration("0", typed);
  expect(screen.queryByText(reason)).toBeTruthy();
  expect(current).toEqual({ "0": 1, "100": 2 });
  expect(iterationInput("0").value).toBe("0");
});

it("takes 007 as 7, even on iteration 7", () => {
  render(<Field initial={{ "5": 1 }} />);
  changeIteration("5", "007");
  expect(current).toEqual({ "7": 1 });
  changeIteration("7", "007");
  expect(screen.queryByText(/already here/)).toBeNull();
  expect(iterationInput("7").value).toBe("7");
});

it("keeps a row's fields on the page when its iteration changes", () => {
  render(<Field initial={{ "0": 1, "100": 2 }} />);
  const value = screen.getByLabelText("Value from iteration 100");
  changeIteration("100", "150");
  expect(screen.getByLabelText("Value from iteration 150")).toBe(value);
  changeIteration("150", "160");
  expect(screen.getByLabelText("Value from iteration 160")).toBe(value);
  // A new row can use the iteration that row had first
  changeIteration("0", "100");
  expect(current).toEqual({ "100": 1, "160": 2 });
  expect(screen.getAllByLabelText(/^Iteration/)).toHaveLength(2);
});
