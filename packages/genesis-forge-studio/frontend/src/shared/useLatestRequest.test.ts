import { renderHook } from "@testing-library/react";
import { expect, it } from "vitest";
import { useLatestRequest } from "./useLatestRequest";

it("says an older request is no longer the latest once another starts", () => {
  const { result } = renderHook(() => useLatestRequest());
  const firstIsLatest = result.current();
  expect(firstIsLatest()).toBe(true);
  const secondIsLatest = result.current();
  expect(firstIsLatest()).toBe(false);
  expect(secondIsLatest()).toBe(true);
});
