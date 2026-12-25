import { expect, it } from "vitest";
import { testRegistry, testSpec } from "../shared/testSpec";
import { layoutOf, openManagerOf } from "./layout";
import type { Selection } from "./selection";

const commandInfo = { type: "command", kinds: [], doc: "", params: { range: { required: true, schema: {} } } };
const contactInfo = { type: "contact", kinds: [], doc: "", params: {} };
const monitorInfo = { type: "monitor", kinds: [], doc: "", params: {} };
const registry = testRegistry({ CommandManager: commandInfo, ContactManager: contactInfo, PowerMonitor: monitorInfo });
const spec = testSpec();
spec.managers.push(
  { id: "command", class: "CommandManager", args: {} },
  { id: "contact", class: "ContactManager", args: {} },
  { id: "power", class: "PowerMonitor", args: {} },
);

function layoutFor(selection: Selection, { pinned = false, inspectorOpen = true } = {}) {
  const open = openManagerOf(spec, registry, selection);
  return layoutOf({ open, registry, selection, pinned, inspectorOpen });
}

it("gives the most room to a manager's page, if it has one", () => {
  expect(layoutFor({ kind: "manager", id: "command" })).toBe("items");
  expect(layoutFor({ kind: "manager", id: "power" })).toBe("editor");
});

it("gives it to the 3D view for what's on the robot", () => {
  expect(layoutFor({ kind: "manager", id: "contact" })).toBe("scene");
  expect(layoutFor({ kind: "scene", part: "terrain" })).toBe("scene");
  expect(layoutFor({ kind: "scene", part: "training" })).toBe("editor");
});

it("gives it to the 3D view when that's expanded, or the inspector is closed", () => {
  expect(layoutFor({ kind: "manager", id: "command" }, { pinned: true })).toBe("scene");
  expect(layoutFor({ kind: "manager", id: "power" }, { inspectorOpen: false })).toBe("scene");
});
