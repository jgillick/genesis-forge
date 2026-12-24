import type { OpenManager } from "../builder/layout";
import type { BuildCheck } from "../builder/useBuildCheck";
import { historyLength, sizeSegments } from "./itemSizes";
import type { ItemSizes } from "./itemSizes";

interface SizeBarProps {
  /** The open observation manager */
  open: OpenManager;
  sizes: ItemSizes;
  /** Building the environment finds the sizes */
  buildCheck: BuildCheck;
  onSelect: (name: string) => void;
}

/**
 * A bar that shows the order of the observations the policy sees, and how many values each adds.
 * To load a policy trained before, these have to be the same as when it was trained.
 */
export function SizeBar({ open, sizes, buildCheck, onSelect }: SizeBarProps) {
  const names = Object.keys(sizes);
  const history = historyLength(open.manager);
  const unknown = names.filter((name) => sizes[name] === null);
  const unknownNote =
    unknown.length === names.length
      ? "Sizes come from building it. "
      : `${unknown.join(", ")} changed since the last build check. `;
  return (
    <div className="size-bar-wrap">
      <div className="size-bar" role="group" aria-label="Where each observation sits">
        {sizeSegments(sizes).map(({ key, size, span }) => {
          const isSelected = key === open.item;
          return (
            <button
              key={key}
              className={`size-seg${isSelected ? " selected" : ""}${size === null ? " unknown" : ""}`}
              aria-pressed={isSelected}
              style={{ flexGrow: size ?? 1 }}
              title={`${key}: ${span}`}
              onClick={() => onSelect(key)}
            >
              <span>{key}</span>
            </button>
          );
        })}
      </div>
      <p className="muted small size-note">
        {history > 1 && <>The policy sees the last {history} steps of these, one after another. </>}
        {unknown.length > 0 && (
          <>
            {unknownNote}
            <button className="link" onClick={buildCheck.run} disabled={buildCheck.running}>
              {buildCheck.running ? "Building…" : "Check build"}
            </button>
          </>
        )}
      </p>
    </div>
  );
}
