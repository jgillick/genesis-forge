import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import type { Experiment } from "../shared/api";
import { NewSpecForm } from "./NewSpecForm";

const spec = (name: string) => ({ id: `spec:${name}`, name, path: `/work/${name}/spec.json` }) as Experiment;

it("lists an example once when it's in the workspace too", () => {
  const examples = [{ id: "example:puck", name: "puck", path: "/work/puck/spec.json" }];
  render(<NewSpecForm specs={[spec("puck"), spec("walk")]} examples={examples} onCreated={() => {}} />);
  const optionsIn = (group: string) =>
    within(screen.getByRole("group", { name: group }))
      .getAllByRole("option")
      .map((option) => option.textContent);
  expect(optionsIn("Examples")).toEqual(["puck"]);
  expect(optionsIn("In this workspace")).toEqual(["A copy of walk"]);
});

it("names the spec after the example, unless you typed a name", () => {
  const examples = ["Puck", "Rover"].map((name) => ({ id: `example:${name}`, name, path: `/${name}` }));
  render(<NewSpecForm specs={[]} examples={examples} onCreated={() => {}} />);
  const name = screen.getByLabelText<HTMLInputElement>("Name");
  const startFrom = (value: string) => fireEvent.change(screen.getByLabelText("Start from"), { target: { value } });

  startFrom("example:Puck");
  expect(name.value).toBe("Puck");
  startFrom("example:Rover");
  expect(name.value).toBe("Rover");
  startFrom("blank");
  expect(name.value).toBe("");

  fireEvent.change(name, { target: { value: "mine" } });
  startFrom("example:Puck");
  expect(name.value).toBe("mine");
});
