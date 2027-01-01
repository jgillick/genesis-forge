import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { testSpec } from "../shared/testSpec";
import { SpecChangesDialog } from "./SpecChangesDialog";
import { specChanges } from "./specChanges";

const rowOf = (setting: string) => screen.getByText(setting).closest("li")?.textContent;

it("lists every change under the part it's in", () => {
  const after = testSpec();
  after.scene.robot.file = "go1.urdf";
  after.managers[2].args.cfg = {
    height: { weight: -2, fn: { $fn: "rewards.base_height" } },
    air_time: { weight: 1, fn: { $fn: "rewards.feet_air_time" } },
  };
  after.managers.splice(1, 1);
  after.training = { ...after.training, seed: 3 };
  render(<SpecChangesDialog changes={specChanges(testSpec(), after)} onClose={() => undefined} />);

  const groups = screen.getAllByRole("heading", { level: 4 }).map((heading) => heading.textContent);
  expect(groups).toEqual(["Robot", "Action", "Rewards", "Training"]);
  expect(rowOf("height › weight")).toBe("height › weight-1→-2");
  expect(rowOf("air_time")).toBe("air_timeAdded");
  expect(rowOf("PositionActionManager")).toBe("PositionActionManagerRemoved");
  expect(rowOf("seed")).toBe("seednot set→3");
});
