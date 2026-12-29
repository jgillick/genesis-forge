// What a spec's managers are for. The outline and the page switcher group them by this.
import type { ManagerData, Registry, SpecData } from "../shared/api";
import { managerType } from "../shared/managers";

/** A group in the outline, for the managers that share a purpose. */
export interface Purpose {
  title: string;
  /**
   * Stands for the group when the outline is too narrow for words. U+FE0E after a symbol makes
   * the browser draw it as text, not as an emoji.
   */
  icon: string;
  /** The manager types in the group, and what to call the only manager of that type */
  types: Record<string, string>;
}

// The first group holds the scene: the robot, its sensors, the terrain and so on. Its managers are
// part of the terrain's page.
export const WORLD: Purpose = { title: "Robot and world", icon: "⌂", types: { terrain: "Terrain" } };
// For managers of a type that no group lists
export const OTHER: Purpose = { title: "Other", icon: "…", types: {} };

// In about the order you put an environment together
export const PURPOSES: Purpose[] = [
  WORLD,
  { title: "How it moves", icon: "⚙\uFE0E", types: { actuator: "Actuators", action: "Actions" } },
  { title: "What it senses", icon: "◉", types: { observation: "Observations", contact: "Contacts" } },
  { title: "What it's asked to do", icon: "→", types: { command: "Commands" } },
  { title: "What it learns from", icon: "★\uFE0E", types: { reward: "Rewards", termination: "Terminations" } },
  { title: "During episodes", icon: "↻", types: { event: "Events" } },
  { title: "As training goes on", icon: "↗\uFE0E", types: { curriculum: "Curriculum" } },
  { title: "Watching", icon: "◔", types: { monitor: "Monitors" } },
  OTHER,
];

/**
 * The managers needed to train, with the text of Train's warning. Training fails without actions
 * or observations, and learns nothing without rewards.
 */
export const NEEDED_TO_TRAIN: Record<string, string> = {
  action: "Actions, for what the policy controls",
  observation: "Observations, for what the policy sees",
  reward: "Rewards, for what it learns from",
};

/** The group that a type of manager goes in. */
export const purposeOf = (type: string): Purpose => PURPOSES.find((purpose) => type in purpose.types) ?? OTHER;

/**
 * What the outline calls a manager. The only manager of its type gets a plain name, like
 * "Rewards". Otherwise it's called by its id.
 */
export function managerTitle(
  spec: SpecData,
  registry: Registry | null,
  manager: ManagerData,
): { title: string; plain: boolean } {
  const type = managerType(registry, manager);
  const plainName = purposeOf(type).types[type];
  const sameType = spec.managers.filter((other) => managerType(registry, other) === type);
  const isOnlyOne = sameType.length === 1;
  return plainName && isOnlyOne ? { title: plainName, plain: true } : { title: manager.id, plain: false };
}

/** The spec's managers in one group. */
export const managersFor = (purpose: Purpose, spec: SpecData, registry: Registry | null): ManagerData[] =>
  spec.managers.filter((manager) => purposeOf(managerType(registry, manager)) === purpose);

/** The types in one group that are needed to train and that the spec has no manager of. */
export function missingTypesFor(purpose: Purpose, spec: SpecData, registry: Registry | null): string[] {
  // Without the catalog, no manager's type is known, so none can be called missing
  if (!registry) return [];
  const usedTypes = new Set(spec.managers.map((manager) => managerType(registry, manager)));
  return Object.keys(NEEDED_TO_TRAIN).filter((type) => type in purpose.types && !usedTypes.has(type));
}
