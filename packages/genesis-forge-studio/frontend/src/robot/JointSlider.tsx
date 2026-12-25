import { useContext } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { FormContext, pointing } from "../forms/formContext";
import { NumberInput } from "../forms/NumberInput";
import type { RobotJoint } from "../shared/api";
import { exactPattern } from "../shared/names";
import { jointRange, roundPosition } from "./pose";

// How many steps a slider has over a joint's range
const SLIDER_STEPS = 500;
// How far the number field's arrows move a joint, in radians or metres
const POSITION_STEP = 0.01;

/** A joint's position, as a slider over the joint's range and as a number. */
export function JointSlider({ joint }: { joint: RobotJoint }) {
  const { posing } = useBuilder();
  const [low, high] = jointRange(joint);
  const value = posing.joints?.[joint.name] ?? 0;
  const unit = joint.type === "prismatic" ? "m" : "rad";
  const { pointAt } = useContext(FormContext);
  return (
    <div className="joint-slider" {...pointing(pointAt, { kind: "joint", patterns: [exactPattern(joint.name)] })}>
      <div className="joint-name mono" title={`${joint.name}: ${low.toFixed(2)} to ${high.toFixed(2)} ${unit}`}>
        {joint.name}
      </div>
      <input
        type="range"
        min={low}
        max={high}
        step={(high - low) / SLIDER_STEPS}
        value={value}
        aria-label={joint.name}
        onChange={(event) => posing.setJoint(joint.name, Number(event.target.value))}
      />
      <NumberInput
        value={roundPosition(value)}
        step={POSITION_STEP}
        label={joint.name}
        onChange={(position) => posing.setJoint(joint.name, position)}
      />
    </div>
  );
}
