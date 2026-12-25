import { FUNCTION_KINDS } from "../code/templates";
import type { Schema } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { capitalize, withArticle } from "../shared/words";

/** A section of a list of items, with its own button to add one. */
export interface ItemSection {
  title: string | null;
  doc: string | null;
  /** What the button adds, like "a reward" */
  adds: string;
  entries: [string, unknown][];
  /** The keys a new item in this section starts with, besides its function */
  extra: Record<string, unknown>;
}

/**
 * The sections of a list of items. Terminations have two, because an item's `time_out` flag says
 * whether it ends the episode as a failure. Other items are all in one section.
 */
export function itemSections(item: Schema, category: string, items: Record<string, unknown>): ItemSection[] {
  const entries = Object.entries(items);
  if (item.properties?.time_out) {
    const isTimeout = (value: unknown) => isPlainObject(value) && value.time_out === true;
    return [
      {
        title: "Terminations",
        doc: "End the episode as a failure, like falling over, which training learns to avoid.",
        adds: "a termination",
        entries: entries.filter(([, value]) => !isTimeout(value)),
        extra: {},
      },
      {
        title: "Timeouts",
        doc: "End the episode without it being a failure, like running out of time, so training doesn't learn to avoid it.",
        adds: "a timeout",
        entries: entries.filter(([, value]) => isTimeout(value)),
        extra: { time_out: true },
      },
    ];
  }
  const noun = FUNCTION_KINDS[category]?.noun;
  if (!noun) return [{ title: null, doc: null, adds: "one", entries, extra: {} }];
  return [{ title: `${capitalize(noun)}s`, doc: null, adds: withArticle(noun), entries, extra: {} }];
}
