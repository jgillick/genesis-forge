import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { expect, it } from "vitest";
import type { Schema } from "../shared/api";
import { ValueField } from "./ValueField";
import { FieldLabelContext, FormContext } from "./formContext";

const names = { joint: [], link: ["base", "FL_foot", "FR_foot"], merged: [] };

/** Shows an optional link_name setting. Returns a function that gives its value. */
function openField(first: unknown) {
  let current = first;
  function Setting() {
    const [value, setValue] = useState(first);
    current = value;
    const schema: Schema = { anyOf: [{ type: "string" }, { type: "null" }] };
    return <ValueField schema={schema} value={value} onChange={setValue} path="fn.args.link_name" />;
  }
  render(
    <FormContext.Provider value={{ registry: null, targets: [], problems: [], managers: [], names }}>
      <FieldLabelContext.Provider value="Link name">
        <Setting />
      </FieldLabelContext.Provider>
    </FormContext.Provider>,
  );
  return () => current;
}
const optionTexts = () => screen.queryAllByRole("option").map((option) => option.textContent);

it("suggests the robot's links as you type, and takes the one you pick", () => {
  const valueNow = openField("base");
  const field = screen.getByRole("combobox", { name: "Link name" });
  fireEvent.focus(field);
  expect(optionTexts()).toEqual(["base", "FL_foot", "FR_foot"]);
  fireEvent.change(field, { target: { value: "foot" } });
  expect(optionTexts()).toEqual(["FL_foot", "FR_foot"]);
  expect(screen.getByText("None of the robot's links match this")).toBeTruthy();
  fireEvent.keyDown(field, { key: "ArrowDown" });
  fireEvent.keyDown(field, { key: "Enter" });
  expect(valueNow()).toBe("FL_foot");
  expect(optionTexts()).toEqual([]);
});

it("keeps a pattern you type, and says what it matches", () => {
  const valueNow = openField("base");
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "FR_.*" } });
  expect(valueNow()).toBe("FR_.*");
  expect(screen.getByText("Matches FR_foot")).toBeTruthy();
});

it("writes None when it's left empty", () => {
  const valueNow = openField("");
  fireEvent.blur(screen.getByRole("combobox"));
  expect(valueNow()).toBeNull();
});
