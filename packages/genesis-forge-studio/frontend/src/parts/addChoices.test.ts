import { expect, it } from "vitest";
import { testRegistry } from "../shared/testSpec";
import { managerChoices } from "./addChoices";

it("offers all of your own managers with your code, whatever their type", () => {
  const manager = (type: string) => ({ type, kinds: [], doc: "", params: {} });
  const registry = testRegistry({
    RewardManager: manager("reward"),
    CommandManager: manager("command"),
    "mine.MyRewardManager": manager("reward"),
    "mine.GaitCommandManager": manager("command"),
  });
  const namesIn = (section: "code" | "commands") => managerChoices(section, registry).map(({ name }) => name);
  expect(namesIn("code")).toEqual(["mine.GaitCommandManager", "mine.MyRewardManager"]);
  expect(namesIn("commands")).toEqual(["CommandManager", "mine.GaitCommandManager"]);
});
