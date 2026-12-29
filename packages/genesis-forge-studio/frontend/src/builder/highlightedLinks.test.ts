import { expect, it } from "vitest";
import type { RobotPreview } from "../shared/api";
import { testRegistry, testSpec } from "../shared/testSpec";
import { highlightedLinks } from "./highlightedLinks";
import type { Selection } from "./selection";

it("tints a contact manager's links only while it's open", () => {
  const registry = testRegistry({ ContactManager: { type: "contact", kinds: [], doc: "", params: {} } });
  const contact = { id: "contact", class: "ContactManager", args: { link_names: ["shin.*"] } };
  const spec = { ...testSpec(), managers: [contact] };
  const links = ["body", "shin", "shin_2"].map((name) => ({ name }));
  const preview = { links, joints: [] } as unknown as RobotPreview;
  const tinted = (selection: Selection) => highlightedLinks(spec, registry, preview, selection, null);

  expect(tinted({ kind: "manager", id: "contact" })).toEqual(["shin", "shin_2"]);
  expect(tinted({ kind: "scene", part: "robot" })).toEqual([]);
  expect(tinted(null)).toEqual([]);
});
