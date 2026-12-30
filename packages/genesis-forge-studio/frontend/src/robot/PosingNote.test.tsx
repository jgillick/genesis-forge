import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { BuilderContext } from "../builder/BuilderContext";
import type { BuilderContextValue } from "../builder/BuilderContext";
import type { Posing } from "./usePosing";
import { PosingNote } from "./PosingNote";

const showNote = (posing: Partial<Posing>) => {
  const builder = { preview: { links: [] }, posing: { error: null, ...posing } } as unknown as BuilderContextValue;
  render(
    <BuilderContext.Provider value={builder}>
      <PosingNote />
    </BuilderContext.Provider>,
  );
  return screen.queryByRole("status");
};

it("shows until Genesis has posed the robot", () => {
  expect(showNote({ lowest: undefined })).toBeTruthy();
});

it("goes away once the robot is posed, even one with no collision shapes", () => {
  expect(showNote({ lowest: -0.1 })).toBeNull();
  expect(showNote({ lowest: null })).toBeNull();
});

it("goes away when Genesis can't pose the robot", () => {
  expect(showNote({ lowest: undefined, error: "no such joint" })).toBeNull();
});
