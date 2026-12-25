import { expect, it } from "vitest";
import type { Schema } from "../shared/api";
import { offeredVariants, variantIndexOf } from "./anyOf";

const NUMBER: Schema = { type: "number" };
const NONE: Schema = { type: "null" };
const TENSOR: Schema = { "x-tensor": true };

it("offers None only when it says something that removing the value doesn't", () => {
  const optional: Schema = { anyOf: [NUMBER, NONE] };
  expect(offeredVariants(optional, 1, false)).toEqual([NUMBER]);
  expect(offeredVariants(optional, 1, true)).toEqual([NUMBER, NONE]);
  expect(offeredVariants(optional, null, false)).toEqual([NUMBER, NONE]);
});

it("offers a tensor only without a number to use instead, or when the value is one", () => {
  const either: Schema = { anyOf: [NUMBER, TENSOR] };
  expect(offeredVariants(either, 1, false)).toEqual([NUMBER]);
  expect(offeredVariants(either, { $tensor: [1] }, false)).toEqual([NUMBER, TENSOR]);
  expect(offeredVariants({ anyOf: [{ type: "string" }, TENSOR] }, "a", false)).toHaveLength(2);
});

it("finds a value's variant, and tries the ones with a type first", () => {
  expect(variantIndexOf([{}, NUMBER], 1)).toBe(1);
  expect(variantIndexOf([NUMBER, {}], "text")).toBe(1);
  expect(variantIndexOf([NUMBER, NONE], "text")).toBe(0);
});
