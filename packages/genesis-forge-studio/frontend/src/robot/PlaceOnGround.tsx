import { useBuilder } from "../builder/BuilderContext";
import { groundHeight, heightOf, setHeight } from "./pose";

// The robot counts as on the ground when it's closer than this
const GROUND_TOLERANCE_M = 0.0005;

/** How far the robot is from the ground, and a button that stands the robot on it. */
export function PlaceOnGround() {
  const { spec, edit, posing } = useBuilder();
  const { lowest } = posing;
  if (lowest === null || lowest === undefined) {
    return (
      <>
        <h4>Height</h4>
        <p className="muted small">
          {lowest === null ? "The robot has no collision shapes to stand on." : "Measuring the robot…"}
        </p>
      </>
    );
  }

  const currentZ = heightOf(spec.scene.robot);
  const targetZ = groundHeight(currentZ, lowest);
  const aboveGround = currentZ - targetZ;
  const isOnGround = Math.abs(aboveGround) < GROUND_TOLERANCE_M;
  const distance = Math.abs(aboveGround).toFixed(3);
  const direction = aboveGround > 0 ? "above" : "into";

  return (
    <>
      <h4>Height</h4>
      <p className="doc">
        Posed like this, the robot's lowest point is at z = <span className="mono">{lowest.toFixed(4)}</span>, so it
        stands on the ground at z = <span className="mono">{targetZ.toFixed(3)}</span>
        {!isOnGround && ` (${distance} m ${direction} the ground at its current height)`}. This uses the collision
        shapes, which are what touch the ground.
      </p>
      <div className="row-actions">
        <button
          className="button secondary"
          disabled={isOnGround}
          onClick={() => edit((draft) => setHeight(draft, targetZ))}
        >
          Place on ground
        </button>
      </div>
      <p className="muted small">
        Sets <span className="mono">scene.robot.pos</span>, which a reset puts it back to.
      </p>
    </>
  );
}
