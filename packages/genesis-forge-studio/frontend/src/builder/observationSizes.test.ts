import { expect, it } from "vitest";
import type { ManagerData } from "../shared/api";
import { testSpec } from "../shared/testSpec";
import { observationSizes } from "./observationSizes";

const observations = (cfg: Record<string, unknown>): ManagerData => ({
  id: "policy",
  class: "ObservationManager",
  args: { cfg },
});

it("knows the size of an item until its function changes", () => {
  const builtManager = observations({ height: { fn: { $fn: "height" } }, speed: { fn: { $fn: "speed" } } });
  const built = {
    spec: { ...testSpec(), managers: [builtManager] },
    result: { ok: true, observation_items: { policy: { height: 1, speed: 3 } } },
  };
  const now = observations({
    height: { fn: { $fn: "height" }, scale: 2 },
    speed: { fn: { $fn: "other" } },
    added: { fn: { $fn: "height" } },
  });
  expect(observationSizes(now, "cfg", built)).toEqual({ height: 1, speed: null, added: null });
});
