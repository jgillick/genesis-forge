// Names in a spec: which ones are allowed, and patterns that match joint and link names

/** `base`, with a number at the end if that name is already taken. */
export function uniqueName(base: string, taken: string[]): string {
  let name = base;
  for (let suffix = 2; taken.includes(name); suffix++) name = `${base}_${suffix}`;
  return name;
}

/** What a copy of an experiment is called, until you name it. */
export const copyName = (name: string) => `${name} copy`;

/** Names a $ref uses for parts of the scene, so no manager can have them. The server refuses them too. */
const RESERVED_IDS = ["robot", "terrain", "terrain_layout", "sensors", "camera", "objects"];

/** The reason something can't be named `name`, or null if it can. */
export function nameProblem(name: string, taken: string[]): string | null {
  const isTaken = taken.includes(name);
  if (isTaken) return `'${name}' is already taken.`;
  // Exported code uses the name for a Python attribute
  const isIdentifier = /^[A-Za-z_]\w*$/.test(name);
  return isIdentifier ? null : "Use letters, digits and _, and don't start with a digit.";
}

/**
 * The reason an item of a manager, like a reward, can't have this name, or null if it can. The server refuses the same.
 */
export function itemNameProblem(name: string, taken: string[]): string | null {
  const isTaken = taken.includes(name);
  if (isTaken) return `'${name}' is already taken.`;
  // In a $ref, what's after a dot is a method of the item's function
  return name.includes(".") ? "A name can't have a dot in it." : null;
}

/** The reason a manager can't have this id, or null if it can. */
export function managerIdProblem(id: string, taken: string[]): string | null {
  const isReserved = RESERVED_IDS.includes(id);
  if (isReserved) return `'${id}' already means part of the scene.`;
  return nameProblem(id, taken);
}

/** An id for a new manager, like "reward_manager" for a RewardManager, with a number at the end if it's taken. */
export function newManagerId(className: string, taken: string[]): string {
  const snakeCase = className.replace(/([a-z0-9])([A-Z])/g, "$1_$2").toLowerCase();
  return uniqueName(snakeCase, taken);
}

/** Whether a pattern matches all of a joint or link name, like Python's re.fullmatch. False for a broken pattern. */
export function fullMatch(pattern: string, name: string): boolean {
  try {
    return new RegExp(`^(?:${pattern})$`).test(name);
  } catch {
    return false;
  }
}

/** Whether a pattern is the exact name, or a regex that matches all of it. Same as genesis_forge.utils.name_matches. */
export const nameMatches = (pattern: string, name: string) => pattern === name || fullMatch(pattern, name);

/** A pattern that matches only this name. Escapes characters like dots, which mean something in a regex. */
export const exactPattern = (name: string) => name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * Patterns for groups of similar names, like ".*_hip_joint" for every hip or "FL_.*" for one leg.
 * Each name is split at its first underscore. A pattern is kept if it matches more than one name,
 * but not all of them.
 */
export function groupPatterns(names: string[]): { pattern: string; count: number }[] {
  const candidates = new Set<string>();
  for (const name of names) {
    const split = name.indexOf("_");
    const hasTwoParts = split > 0 && split < name.length - 1;
    if (!hasTwoParts) continue;
    candidates.add(`${exactPattern(name.slice(0, split))}_.*`);
    candidates.add(`.*_${exactPattern(name.slice(split + 1))}`);
  }
  const counted = [...candidates].map((pattern) => {
    const matched = names.filter((name) => fullMatch(pattern, name));
    return { pattern, count: matched.length };
  });
  const groups = counted.filter(({ count }) => count > 1 && count < names.length);
  return groups.sort((first, second) => first.pattern.localeCompare(second.pattern));
}
