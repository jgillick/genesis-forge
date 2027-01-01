import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import type { Experiment } from "../shared/api";
import { NewSpecForm } from "./NewSpecForm";

const spec = (name: string) => ({ id: `spec:${name}`, name, path: `/work/${name}/spec.json` }) as Experiment;

// jsdom has no layout, so it has no scrolling
Element.prototype.scrollIntoView = () => {};

const openStartFrom = () =>
  fireEvent.click(within(screen.getByRole("group", { name: "Start from" })).getByRole("button"));

it("lists an example once when it's in the workspace too", () => {
  const examples = [{ id: "example:puck", name: "puck", path: "/work/puck/spec.json" }];
  render(<NewSpecForm specs={[spec("puck"), spec("walk")]} examples={examples} onCreated={() => {}} />);
  openStartFrom();
  const options = screen.getAllByRole("option").map((option) => option.textContent);
  expect(options).toEqual([expect.stringContaining("Blank template"), "puck", expect.stringContaining("walk")]);
});

it("names the spec after the example, unless you typed a name", () => {
  const examples = ["Puck", "Rover"].map((name) => ({ id: `example:${name}`, name, path: `/${name}` }));
  render(<NewSpecForm specs={[spec("walk")]} examples={examples} onCreated={() => {}} />);
  const name = screen.getByLabelText<HTMLInputElement>("Name");
  const startFrom = (choice: string) => {
    openStartFrom();
    fireEvent.click(screen.getByRole("option", { name: new RegExp(`^${choice}`) }));
  };

  startFrom("Puck");
  expect(name.value).toBe("Puck");
  startFrom("Rover");
  expect(name.value).toBe("Rover");
  startFrom("walk");
  expect(name.value).toBe("walk copy");
  startFrom("Blank template");
  expect(name.value).toBe("");

  fireEvent.change(name, { target: { value: "mine" } });
  startFrom("Puck");
  expect(name.value).toBe("mine");
});
