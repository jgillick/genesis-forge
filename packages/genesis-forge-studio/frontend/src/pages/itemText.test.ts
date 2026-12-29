import { expect, it } from "vitest";
import { itemSettingText } from "./itemText";

it("shows a manager's condition with its arguments", () => {
  const when = { $ref: "velocity_command.when_moving" };
  expect(itemSettingText(when)).toBe("→ velocity_command.when_moving");
  expect(itemSettingText({ ...when, args: { threshold: 0.1 } })).toBe("→ velocity_command.when_moving: threshold 0.1");
});
