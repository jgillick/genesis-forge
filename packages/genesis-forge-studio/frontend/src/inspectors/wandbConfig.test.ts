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

it("keeps the logger in the form it was written in", () => {
  const logger = { class_name: "WandbLogWriter", project_name: "go2" };
  const cfg = { seed: 1, logger };
  expect(wandbProject(cfg)).toBe("go2");
  expect(withWandbProject(cfg, "walk")).toEqual({ seed: 1, logger: { ...logger, project_name: "walk" } });
  expect(withWandbProject(cfg, "")).toEqual({ seed: 1 });
});

it("changes nothing when the project is the same", () => {
  const configs = [
    { logger: "wandb", wandb_project: "go2" },
    { logger: "WandbLogWriter", wandb_project: "go2" },
    { logger: { class_name: "WandbLogWriter", project_name: "go2" } },
    // It doesn't say which project yet
    { logger: "wandb" },
    { logger: "tensorboard" },
  ];
  for (const cfg of configs) {
    expect(withWandbProject(cfg, wandbProject(cfg))).toBe(cfg);
  }
});
