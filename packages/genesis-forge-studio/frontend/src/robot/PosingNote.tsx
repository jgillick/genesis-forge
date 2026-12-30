import { useBuilder } from "../builder/BuilderContext";

/**
 * Says that the robot isn't in its pose yet. Its shape is cached, so it can show seconds before Genesis has started and
 * posed it. Until then, it's at the origin with its joints at zero.
 */
export function PosingNote() {
  const { preview, posing } = useBuilder();
  const isWaiting = preview !== null && posing.lowest === undefined && !posing.error;
  if (!isWaiting) return null;
  return (
    <div className="posing-note" role="status">
      <span className="posing-spinner" aria-hidden />
      Posing the robot…
    </div>
  );
}
