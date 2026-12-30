import { fireEvent, render, screen, within } from "@testing-library/react";
import { useState } from "react";
import { expect, it, vi } from "vitest";
import { BuilderContext } from "../builder/BuilderContext";
import type { BuilderContextValue } from "../builder/BuilderContext";
import { SettingSearch } from "../builder/SettingSearch";
import type { Selection } from "../builder/selection";
import { FormContext } from "../forms/formContext";
import type { ShownSetting } from "../forms/formContext";
import type { ManagerInfo, Registry, Schema, SpecData } from "../shared/api";
import { testRegistry, testSpec } from "../shared/testSpec";
import { missingParts } from "./missingParts";
import { PartPage } from "./PartPage";
import { PartRail } from "./PartRail";
import { rowKeyOf, specRows } from "./specRows";
import { useOpenPart } from "./useOpenPart";

const items = (kind: string): Schema => ({
  type: "object",
  additionalProperties: {
    type: "object",
    required: ["fn"],
    properties: { fn: { "x-fn": kind }, ...(kind === "reward" && { weight: { type: "number" } }) },
  },
});
const manager = (type: string, kind?: string): ManagerInfo => ({
  type,
  kinds: [],
  doc: "",
  params: kind ? { cfg: { required: false, schema: items(kind) } } : {},
});
const fn = (category: string, params = {}, doc = "") =>
  ({ category, doc, params }) as unknown as Registry["functions"][string];
const registry: Registry = {
  ...testRegistry({
    ActuatorManager: manager("actuator"),
    PositionActionManager: manager("action"),
    RewardManager: manager("reward", "reward"),
    ObservationManager: manager("observation", "observation"),
    EventManager: {
      ...manager("event"),
      params: {
        on_reset: { required: false, schema: items("event") },
        on_interval: { required: false, schema: items("event") },
      },
    },
  }),
  functions: {
    "rewards.base_height": fn(
      "reward",
      { target_height: { required: false, schema: { type: "number" }, default: 0.3 } },
      "Penalize being far from a height.",
    ),
    "observations.base_height": fn("observation"),
    "events.push": fn("event"),
  },
};

/** Shows the rail, and the part that's open, as the builder does. Returns the spec as it is now. */
function openBuilder(spec: SpecData, first: Selection = null, isWide = false) {
  let current = spec;
  function Builder() {
    const [shown, setShown] = useState(spec);
    const [open, setOpen] = useState<{ selection: Selection; setting?: ShownSetting }>({ selection: first });
    current = shown;
    const { selection } = open;
    const rows = specRows(shown, registry);
    const missing = missingParts(rows, registry);
    const part = useOpenPart(selection, rows, shown, registry);
    const edit = (change: (draft: SpecData) => void) => {
      const draft = structuredClone(shown);
      change(draft);
      setShown(draft);
    };
    const select = (next: Selection, setting?: string) =>
      setOpen({ selection: next, setting: setting === undefined ? undefined : { path: setting } });
    const close = () => select(part && { kind: "part", part });
    const builder = {
      spec: shown,
      registry,
      rows,
      selection,
      edit,
      select,
      close,
      preview: null,
    } as unknown as BuilderContextValue;
    const form = { registry, targets: [], problems: [], managers: shown.managers, shownSetting: open.setting };
    return (
      <BuilderContext.Provider value={builder}>
        <FormContext.Provider value={form}>
          <SettingSearch />
          <PartRail current={part} missing={missing} />
          {part && (
            <PartPage part={part} openRow={rowKeyOf(selection, shown, registry)} missing={missing} isWide={isWide} />
          )}
        </FormContext.Provider>
      </BuilderContext.Provider>
    );
  }
  render(<Builder />);
  return { specNow: () => current };
}

// jsdom has no layout, so it has no scrolling
Element.prototype.scrollIntoView = () => {};
vi.stubGlobal(
  "ResizeObserver",
  class {
    observe() {}
    disconnect() {}
  },
);

it("opens a part from the rail, a row in place, and closes the part again", () => {
  openBuilder(testSpec());
  fireEvent.click(screen.getByRole("button", { name: /^Rewards/ }));
  expect(screen.getByRole("heading", { level: 1, name: "Rewards" })).toBeTruthy();

  const row = screen.getByRole("button", { name: /^height/ });
  fireEvent.click(row);
  expect(row.getAttribute("aria-expanded")).toBe("true");
  expect(screen.getByLabelText("Weight")).toBeTruthy();
  fireEvent.click(row);
  expect(row.getAttribute("aria-expanded")).toBe("false");

  fireEvent.click(screen.getByRole("button", { name: /^Rewards/ }));
  expect(screen.queryByRole("heading", { level: 1 })).toBeNull();
});

it("shows the first row's settings beside the list when there's room, and then the row you pick", () => {
  const spec = testSpec();
  spec.managers[2].args.cfg = {
    height: { weight: -1, fn: { $fn: "rewards.base_height" } },
    second: { weight: 2, fn: { $fn: "rewards.base_height" } },
  };
  openBuilder(spec, { kind: "part", part: "rewards" }, true);
  expect(screen.getByRole("region", { name: "height" })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: /^second/ }));
  expect(screen.queryByRole("region", { name: "height" })).toBeNull();
  expect(screen.getByRole("region", { name: "second" })).toBeTruthy();
  // There's room for the settings that aren't set, too
  expect(screen.getByRole("button", { name: /Set Target height, default 0.3/ })).toBeTruthy();
});

it("opens a manager's settings from the heading of its list", () => {
  openBuilder(testSpec(), { kind: "part", part: "rewards" });
  const settings = screen.getByRole("button", { name: "Settings of rewards" });
  fireEvent.click(settings);
  expect(settings.getAttribute("aria-expanded")).toBe("true");
  expect(screen.getByRole("button", { name: "Remove rewards" })).toBeTruthy();
  fireEvent.click(settings);
  expect(screen.queryByRole("button", { name: "Remove rewards" })).toBeNull();
});

it("adds to the manager whose heading the button is in", () => {
  const spec = testSpec();
  for (const id of ["first", "second"]) {
    const cfg = { [`${id}_height`]: { fn: { $fn: "observations.base_height" } } };
    spec.managers.push({ id, class: "ObservationManager", args: { cfg } });
  }
  const { specNow } = openBuilder(spec, { kind: "part", part: "observations" });
  const [first, second] = screen.getAllByRole("region", { name: "Policy observations" });
  expect(within(first).getByRole("button", { name: /^first_height/ })).toBeTruthy();
  expect(within(first).queryByRole("button", { name: /^second_height/ })).toBeNull();
  fireEvent.click(within(second).getByRole("button", { name: "Add an observation" }));
  fireEvent.click(screen.getByRole("option", { name: /base_height/ }));
  expect(Object.keys(specNow().managers[4].args.cfg as object)).toEqual(["second_height", "base_height"]);
});

it("adds an observation to a spec with no observation manager, and opens it", () => {
  const { specNow } = openBuilder(testSpec());
  fireEvent.click(screen.getByRole("button", { name: /^Observations.*Add an observation/ }));
  fireEvent.click(screen.getByRole("button", { name: "Add an observation" }));
  fireEvent.click(screen.getByRole("option", { name: /base_height/ }));

  const [observations] = specNow().managers.slice(-1);
  expect(observations).toMatchObject({
    class: "ObservationManager",
    args: { cfg: { base_height: { fn: { $fn: "observations.base_height" } } } },
  });
  expect(screen.queryByText("It can't train without this.")).toBeNull();
  expect(screen.getByRole("button", { name: /^base_height/, expanded: true })).toBeTruthy();
});

it("trains with the first privileged observation", () => {
  const { specNow } = openBuilder(testSpec(), { kind: "part", part: "observations" });
  const extra = screen.getByRole("region", { name: "Privileged observations" });
  fireEvent.click(within(extra).getByRole("button", { name: "Add privileged" }));
  fireEvent.click(screen.getByRole("option", { name: /base_height/ }));
  expect(specNow().managers.slice(-1)[0].args.name).toBe("privileged");
  expect(specNow().training?.cfg).toEqual({ obs_groups: { actor: ["policy"], critic: ["policy", "privileged"] } });
});

it("stops training with the privileged observations when their manager is removed", () => {
  const spec = testSpec();
  const cfg = { height: { fn: { $fn: "observations.base_height" } } };
  spec.managers.push(
    { id: "seen", class: "ObservationManager", args: { cfg } },
    { id: "extra", class: "ObservationManager", args: { name: "privileged", cfg } },
  );
  spec.training = { cfg: { obs_groups: { actor: ["policy"], critic: ["policy", "privileged"] } } };
  const { specNow } = openBuilder(spec, { kind: "manager", id: "extra" });
  fireEvent.click(screen.getByRole("button", { name: "Remove extra" }));
  expect(specNow().training?.cfg).toEqual({ obs_groups: { actor: ["policy"], critic: ["policy"] } });
  expect(screen.getByRole("heading", { level: 1, name: "Observations" })).toBeTruthy();
});

it("adds a penalty with a negative weight", () => {
  const { specNow } = openBuilder(testSpec(), { kind: "part", part: "rewards" });
  fireEvent.click(screen.getByRole("button", { name: "Add a reward" }));
  fireEvent.click(screen.getByRole("option", { name: /base_height/ }));
  expect(specNow().managers[2].args.cfg).toHaveProperty("base_height.weight", -1);
});

it("gives an event a name that no other event has, whenever it happens", () => {
  const spec = testSpec();
  const push = { fn: { $fn: "events.push" } };
  spec.managers.push({ id: "events", class: "EventManager", args: { on_reset: { push } } });
  const { specNow } = openBuilder(spec, { kind: "part", part: "events" });
  fireEvent.click(
    within(screen.getByRole("region", { name: "On interval" })).getByRole("button", { name: "Add an event" }),
  );
  fireEvent.click(screen.getByRole("option", { name: /push/ }));
  expect(specNow().managers[3].args).toEqual({ on_reset: { push }, on_interval: { push_2: push } });

  const name = screen.getByDisplayValue("push_2");
  fireEvent.change(name, { target: { value: "push" } });
  fireEvent.blur(name);
  expect(screen.getByText("'push' is already taken.")).toBeTruthy();
});

it("stays on the part when a row is removed", () => {
  const { specNow } = openBuilder(testSpec(), { kind: "manager", id: "rewards", item: "height" });
  fireEvent.click(screen.getByRole("button", { name: "Remove this reward" }));
  expect(specNow().managers[2].args.cfg).toEqual({});
  expect(screen.getByRole("heading", { level: 1, name: "Rewards" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Add a reward" })).toBeTruthy();
});

it("finds a setting that isn't set, and shows it", () => {
  openBuilder(testSpec());
  const search = screen.getByRole("combobox", { name: "Find any setting" });
  fireEvent.change(search, { target: { value: "target height" } });
  expect(screen.getByRole("option", { name: /Target height: 0.3/ })).toBeTruthy();
  fireEvent.keyDown(search, { key: "Enter" });
  expect(screen.getByRole("button", { name: /Set Target height, default 0.3/ })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Hide the setting you haven't changed" })).toBeTruthy();
});

it("shows a setting again when you search for it again", () => {
  openBuilder(testSpec());
  const goToHeight = () => {
    const search = screen.getByRole("combobox", { name: "Find any setting" });
    fireEvent.change(search, { target: { value: "target height" } });
    fireEvent.keyDown(search, { key: "Enter" });
  };
  goToHeight();
  fireEvent.click(screen.getByRole("button", { name: "Hide the setting you haven't changed" }));
  expect(screen.queryByRole("button", { name: /Set Target height/ })).toBeNull();
  goToHeight();
  expect(screen.getByRole("button", { name: /Set Target height/ })).toBeTruthy();
});

it("edits the networks' settings without a way to lose one", () => {
  const spec = testSpec();
  spec.training = { cfg: { actor: { activation: "elu", hidden_dims: [256, 128] } } };
  const { specNow } = openBuilder(spec, { kind: "scene", part: "network" });
  expect(screen.queryByRole("button", { name: /back to the default/ })).toBeNull();
  fireEvent.change(screen.getByLabelText("Hidden dims 2"), { target: { value: "64" } });
  expect(specNow().training?.cfg).toHaveProperty("actor.hidden_dims", [256, 64]);
});

it("goes to a search result as soon as you press on it, and marks its setting", () => {
  openBuilder(testSpec());
  fireEvent.change(screen.getByRole("combobox", { name: "Find any setting" }), { target: { value: "weight" } });
  fireEvent.mouseDown(screen.getAllByRole("option", { name: /^Weight: .*height/ })[0]);
  expect(screen.queryByRole("option")).toBeNull();
  expect(screen.getByRole("heading", { level: 1, name: "Rewards" })).toBeTruthy();
  expect(document.querySelector(".param.found")?.textContent).toContain("Weight");
});

/** Opens three rewards, and returns a function that lists them in the spec's order. */
function openRewards() {
  const spec = testSpec();
  const reward = { weight: 1, fn: { $fn: "rewards.base_height" } };
  spec.managers[2].args.cfg = { first: reward, second: reward, third: reward };
  const { specNow } = openBuilder(spec, { kind: "part", part: "rewards" });
  return () => Object.keys(specNow().managers[2].args.cfg as object);
}

it("reorders a list with the arrow keys", () => {
  const order = openRewards();
  const press = (name: string, key: string) =>
    fireEvent.keyDown(screen.getByRole("button", { name: new RegExp(`^Reorder ${name}`) }), { key });
  press("first", "ArrowDown");
  expect(order()).toEqual(["second", "first", "third"]);
  press("third", "ArrowUp");
  expect(order()).toEqual(["second", "third", "first"]);
  // The ends stay where they are
  press("first", "ArrowDown");
  press("second", "ArrowUp");
  expect(order()).toEqual(["second", "third", "first"]);
});

it("reorders a list by dragging, unless you press Escape", () => {
  const order = openRewards();
  // jsdom has no layout, so give each row a place, 40 pixels apart
  const rows = Array.from(document.querySelectorAll(".part-row"));
  rows.forEach((row, index) => {
    row.getBoundingClientRect = () => ({ top: index * 40 }) as DOMRect;
  });
  const drag = () => {
    fireEvent.pointerDown(screen.getByRole("button", { name: /^Reorder first/ }), { button: 0, clientY: 0 });
    fireEvent.pointerMove(window, { clientY: 70 });
  };
  drag();
  fireEvent.keyDown(window, { key: "Escape" });
  fireEvent.pointerUp(window, { clientY: 70 });
  expect(order()).toEqual(["first", "second", "third"]);

  drag();
  fireEvent.pointerUp(window, { clientY: 70 });
  expect(order()).toEqual(["second", "first", "third"]);
});

it("keeps a row in its own manager's list when two managers are shown together", () => {
  const spec = testSpec();
  const reward = { weight: 1, fn: { $fn: "rewards.base_height" } };
  spec.managers[2].args.cfg = { first: reward, second: reward };
  spec.managers.push({ id: "more", class: "RewardManager", args: { cfg: { third: reward, fourth: reward } } });
  const { specNow } = openBuilder(spec, { kind: "part", part: "rewards" });
  const order = () =>
    specNow()
      .managers.slice(2)
      .map((manager) => Object.keys(manager.args.cfg as object));
  const press = (name: string, key: string) =>
    fireEvent.keyDown(screen.getByRole("button", { name: new RegExp(`^Reorder ${name}`) }), { key });
  // The end of one list, and the start of the next
  press("second", "ArrowDown");
  press("third", "ArrowUp");
  expect(order()).toEqual([
    ["first", "second"],
    ["third", "fourth"],
  ]);
  press("first", "ArrowDown");
  press("fourth", "ArrowUp");
  expect(order()).toEqual([
    ["second", "first"],
    ["fourth", "third"],
  ]);
});
