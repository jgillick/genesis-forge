// How many values each observation gives the policy, and where they are in what it sees
import type { ManagerData } from "../shared/api";

/** Each observation's size, or null where it's unknown because the item is new or has changed. */
export type ItemSizes = Record<string, number | null>;

/** How many steps of the observations the policy sees at once. */
export const historyLength = (manager: ManagerData) =>
  typeof manager.args.history_len === "number" ? manager.args.history_len : 1;

/** The size of all the observations together, or null if any item's size is unknown. */
export function totalSize(sizes: ItemSizes): number | null {
  let total = 0;
  for (const size of Object.values(sizes)) {
    if (size === null) return null;
    total += size;
  }
  return total;
}

interface SizeSegment {
  key: string;
  size: number | null;
  /** Which of the policy's values the observation fills, like "values 3–5" */
  span: string;
}

/** Each observation's place in what the policy sees. Places after an unknown size are unknown too. */
export function sizeSegments(sizes: ItemSizes): SizeSegment[] {
  const segments: SizeSegment[] = [];
  let start: number | null = 0;
  for (const [key, size] of Object.entries(sizes)) {
    if (start === null || size === null) {
      segments.push({ key, size, span: "size unknown" });
      start = null;
      continue;
    }
    const span = size === 1 ? `value ${start}` : `values ${start}–${start + size - 1}`;
    segments.push({ key, size, span });
    start += size;
  }
  return segments;
}
