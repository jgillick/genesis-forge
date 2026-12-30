import { renderHook } from "@testing-library/react";
import { expect, it } from "vitest";
import type { Selection } from "../builder/selection";
import { testRegistry, testSpec } from "../shared/testSpec";
import { specRows } from "./specRows";
import { useOpenPart } from "./useOpenPart";

it("stays in the part when undo takes away the manager that's open", () => {
  const registry = testRegistry({ CommandManager: { type: "command", kinds: [], doc: "", params: {} } });
  const before = testSpec();
  const added = testSpec();
  added.managers.push({ id: "speed", class: "CommandManager", args: {} });
  const { result, rerender } = renderHook(
    ({ page, spec }: { page: Selection; spec: typeof added }) =>
      useOpenPart(page, specRows(spec, registry), spec, registry),
    { initialProps: { page: { kind: "manager", id: "speed" } as Selection, spec: added } },
  );
  expect(result.current).toBe("commands");
  rerender({ page: { kind: "manager", id: "speed" }, spec: before });
  expect(result.current).toBe("commands");
  rerender({ page: null, spec: before });
  expect(result.current).toBeNull();
});
