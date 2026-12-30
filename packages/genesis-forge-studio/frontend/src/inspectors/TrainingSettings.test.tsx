import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { BuilderContext } from "../builder/BuilderContext";
import type { BuilderContextValue } from "../builder/BuilderContext";
import type { SpecData } from "../shared/api";
import { TrainingSettings } from "./TrainingSettings";

it("keeps the runner, which has no field, when another setting changes", () => {
  const spec = { training: { runner: "rsl_rl", num_envs: 4096 } } as unknown as SpecData;
  const edit = (change: (draft: SpecData) => void) => change(spec);
  render(
    <BuilderContext.Provider value={{ spec, edit, registry: null } as unknown as BuilderContextValue}>
      <TrainingSettings />
    </BuilderContext.Provider>,
  );
  expect(screen.queryByText(/runner/i)).toBeNull();
  const envs = screen.getByDisplayValue("4096");
  fireEvent.change(envs, { target: { value: "64" } });
  fireEvent.blur(envs);
  expect(spec.training).toEqual({ runner: "rsl_rl", num_envs: 64 });
});
