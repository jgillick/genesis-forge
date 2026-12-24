import { expect, it } from "vitest";
import { wandbProject, withWandbProject } from "./wandbConfig";

it("turns wandb on and off, and keeps the rest of the config", () => {
  const cfg = { seed: 1 };
  const on = withWandbProject(cfg, "go2");
  expect(on).toEqual({ seed: 1, logger: "wandb", wandb_project: "go2" });
  expect(wandbProject(on)).toBe("go2");
  expect(withWandbProject(on, "")).toEqual(cfg);
  expect(withWandbProject(on, undefined)).toEqual(cfg);
  expect(wandbProject(cfg)).toBeUndefined();
});

it("keeps another logger that's in the config", () => {
  const cfg = { logger: { class_name: "NeptuneLogWriter", project_name: "go2" } };
  expect(withWandbProject(cfg, undefined)).toEqual(cfg);
});
