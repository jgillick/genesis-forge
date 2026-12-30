import { useBuilder } from "../builder/BuilderContext";

/**
 * Says that the robot isn't in its pose yet. Posing it can take seconds, because Genesis may have to start first. The
 * robot's shape is cached, so it's already showing by then.
 */
export function PosingNote() {
  const { posing } = useBuilder();
  if (!posing.isPosing) return null;
  return (
    <div className="posing-note" role="status">
      <span className="posing-spinner" aria-hidden />
      Posing the robot…
    </div>
  );
}
