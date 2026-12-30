import { expect, it } from "vitest";
import type { TrainedWith } from "../shared/api";
import { quoteForShell, summaryText } from "./trainedWithText";

const trainedWith: TrainedWith = {
  log_dir: "/logs/walk",
  spec: null,
  seed: 1,
  git: [{ name: "walk", commit: "1a2b3c4d5e6f", branch: "main", changed: ["train.py", "env.py"] }],
  checkpoints: [],
};

it("quotes only the arguments a shell would change", () => {
  expect(quoteForShell("--num_envs=4096")).toBe("--num_envs=4096");
  expect(quoteForShell("my run")).toBe("'my run'");
  expect(quoteForShell("Dev's run")).toBe("'Dev'\\''s run'");
});

it("sums up the seed, the commit and the spec's changes", () => {
  const change = { group: "Experiment", setting: "name", before: "walk", after: "run" };
  expect(summaryText(trainedWith, [change])).toBe(
    "seed 1 · main @ 1a2b3c4 + 2 uncommitted · 1 change to the experiment since",
  );
  expect(summaryText({ ...trainedWith, seed: null, git: [] }, [])).toBe("experiment not changed since");
});
