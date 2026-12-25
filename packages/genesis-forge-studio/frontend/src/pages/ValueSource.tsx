import type { Claim } from "./jointClaims";

interface ValueSourceProps {
  claim: Claim;
  /** Whether the value is written for this joint alone */
  isOwn: boolean;
  /** How many joints get their value from the same pattern, with this one */
  sharedCount: number;
  onGiveOwn: () => void;
  onRemoveOwn: () => void;
}

/** Where a joint's value comes from, with a button to give it its own value or take that away. */
export function ValueSource({ claim, isOwn, sharedCount, onGiveOwn, onRemoveOwn }: ValueSourceProps) {
  if (isOwn) {
    return (
      <span className="joint-source muted small">
        This joint's own.{" "}
        <button className="link-button" onClick={onRemoveOwn}>
          Remove
        </button>
      </span>
    );
  }
  const others = sharedCount - 1;
  const isShared = others > 0;
  return (
    <span className="joint-source muted small">
      {claim.pattern === null ? (
        "For every joint"
      ) : (
        <>
          From <span className="mono">{claim.pattern}</span>
        </>
      )}
      {isShared && `, with ${others} other joint${others > 1 ? "s" : ""}`}.{" "}
      {isShared && (
        <button className="link-button" onClick={onGiveOwn}>
          Only this joint
        </button>
      )}
    </span>
  );
}
