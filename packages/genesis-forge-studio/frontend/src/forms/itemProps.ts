import type { Schema } from "../shared/api";

/** The props of a component that edits one item, like a reward. */
export interface ItemProps {
  name: string;
  /** The schema of the item */
  item: Schema;
  value: unknown;
  path: string;
  onChange: (value: unknown) => void;
  /** Renames the item. Returns null, or the reason the new name is refused. */
  onRename: (to: string) => string | null;
}
