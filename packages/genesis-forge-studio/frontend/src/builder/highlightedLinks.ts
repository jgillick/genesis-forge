// Which of the robot's links the 3D view tints
import type { Registry, RobotPreview, SpecData } from "../shared/api";
import type { NameTarget } from "../forms/formContext";
import { managerType } from "../shared/managers";
import { exactPattern, nameMatches } from "../shared/names";
import { onlyLookedAt } from "./selection";
import type { Selection } from "./selection";

/** An argument that's a string or a list of strings, as a list. Anything else in it is left out. */
export function stringsIn(value: unknown): string[] {
  if (typeof value === "string") return [value];
  return Array.isArray(value) ? value.filter((entry): entry is string => typeof entry === "string") : [];
}

/**
 * The links to tint in the 3D view. A field you point at comes first, so you can check a pattern
 * as you write it. Otherwise it's the links of the selected actuator or contact manager, or else
 * of every contact manager.
 */
export function highlightedLinks(
  spec: SpecData,
  registry: Registry | null,
  preview: RobotPreview | null,
  selection: Selection,
  pointed: NameTarget | null,
): string[] {
  if (!preview) return [];
  const matchesAny = (patterns: string[], name: string) => patterns.some((pattern) => nameMatches(pattern, name));
  const linksMatching = (patterns: string[]) =>
    preview.links.map((link) => link.name).filter((name) => matchesAny(patterns, name));
  // A joint is shown by the link it moves
  const linksOfJoints = (patterns: string[]) =>
    preview.joints.filter((joint) => matchesAny(patterns, joint.name)).map((joint) => joint.link);

  if (pointed) return pointed.kind === "joint" ? linksOfJoints(pointed.patterns) : linksMatching(pointed.patterns);
  // The 3D view already colors a selected link or site, so don't tint others beside it
  const isQuickLook = onlyLookedAt(selection);
  if (isQuickLook) return [];

  if (selection?.kind === "manager") {
    const selected = spec.managers.find((manager) => manager.id === selection.id);
    const type = selected && managerType(registry, selected);
    // The selected joint, or else every joint the manager drives
    if (type === "actuator" && selection.item) return linksOfJoints([exactPattern(selection.item)]);
    if (type === "actuator") return linksOfJoints(stringsIn(selected?.args.joint_names));
    if (type === "contact") return linksMatching(stringsIn(selected?.args.link_names));
  }
  const contactManagers = spec.managers.filter((manager) => managerType(registry, manager) === "contact");
  return linksMatching(contactManagers.flatMap((manager) => stringsIn(manager.args.link_names)));
}
