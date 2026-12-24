import { expect, it } from "vitest";
import type { ParamInfo } from "../shared/api";
import { shownParams } from "./paramVisibility";

const number: ParamInfo = { required: false, schema: { type: "number" } };

it("offers an argument that a manager replaces only when the class takes no manager", () => {
  expect(shownParams({ entity: number }, {})).toEqual(["entity"]);
  expect(shownParams({ entity: number, actuator_manager: number }, {})).toEqual(["actuator_manager"]);
});

it("shows deprecated arguments and optional tensors only once they're set", () => {
  const params: Record<string, ParamInfo> = {
    old: { ...number, deprecated: true },
    command: { required: false, schema: { anyOf: [{ "x-tensor": true }, { type: "null" }] } },
    scale: number,
  };
  expect(shownParams(params, {})).toEqual(["scale"]);
  expect(shownParams(params, { old: 1, command: null })).toEqual(["old", "command", "scale"]);
});
