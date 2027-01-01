// The names and patterns the name picker suggests
import type { NameTarget } from "./formContext";
import { EVERY_NAME, matching } from "./namePatterns";
import { exactPattern, groupPatterns } from "../shared/names";

/** A choice in the name picker's list. */
export interface NameOption {
  pattern: string;
  label: string;
  /** How many names the pattern matches */
  note?: string;
  /** The pattern is the text you typed, not a suggestion */
  typed?: boolean;
}

/**
 * The names and patterns to suggest: every name, then groups like every hip, then each name.
 * Leaves out patterns the field already has, and names those patterns already cover.
 */
function nameOptions(kind: NameTarget["kind"], names: string[], taken: string[], covered: string[]): NameOption[] {
  const everyName: NameOption = {
    pattern: EVERY_NAME,
    label: `Every ${kind}`,
    note: names.length ? `${names.length}` : undefined,
  };
  const groups: NameOption[] = groupPatterns(names).map(({ pattern, count }) => ({
    pattern,
    label: pattern,
    note: `${count}`,
  }));
  const singles: NameOption[] = names
    .filter((name) => !covered.includes(name))
    .map((name) => ({ pattern: exactPattern(name), label: name }));
  return [everyName, ...groups, ...singles].filter((option) => !taken.includes(option.pattern));
}

/**
 * The suggestions that contain the typed text, ignoring case. The typed text itself comes last,
 * as a pattern to add, so that Enter takes a suggestion first.
 */
export function searchNames(
  kind: NameTarget["kind"],
  names: string[],
  taken: string[],
  covered: string[],
  query: string,
): NameOption[] {
  const wanted = query.toLowerCase();
  const found = nameOptions(kind, names, taken, covered).filter((option) =>
    `${option.label} ${option.pattern}`.toLowerCase().includes(wanted),
  );
  const canAddTyped = query !== "" && !taken.includes(query) && !found.some((option) => option.pattern === query);
  if (!canAddTyped) return found;
  const note = names.length ? `${matching(query, names).length}` : undefined;
  return [...found, { pattern: query, label: query, note, typed: true }];
}
