import { AnyInput } from "../forms/AnyInput";
import { NoisyNumber } from "../forms/NoisyNumber";
import type { ParamInfo } from "../shared/api";
import { tagOf } from "../shared/json";
import { exactPattern } from "../shared/names";
import { humanize } from "../shared/words";
import { claimFor, withoutOwnValue, withOwnValue, withSharedValue } from "./jointClaims";
import { jointSettingText } from "./jointText";
import { ValueSource } from "./ValueSource";

interface JointParamProps {
  name: string;
  info: ParamInfo;
  /** The setting as the spec has it, for all the joints */
  setting: unknown;
  joint: string;
  /** The names of all the joints the manager's page lists */
  jointNames: string[];
  /** Called with undefined to take the setting out of the spec */
  onChange: (setting: unknown) => void;
}

/** One setting's value for a joint, and where the value comes from. */
export function JointParam({ name, info, setting, joint, jointNames, onChange }: JointParamProps) {
  const claim = claimFor(setting, joint);
  const giveOwn = (value: unknown) => onChange(withOwnValue(setting, joint, value));

  return (
    <div className="param joint-param">
      <div className="param-name" title={info.doc ?? name}>
        <span>{name === "default_pos" ? "Default position" : humanize(name)}</span>
      </div>
      <div className="param-value">
        {claim ? (
          <>
            <JointValue value={claim.value} onChange={(value) => onChange(withSharedValue(setting, claim, value))} />
            <ValueSource
              claim={claim}
              isOwn={claim.pattern === exactPattern(joint) || claim.pattern === joint}
              sharedCount={jointNames.filter((other) => claimFor(setting, other)?.pattern === claim.pattern).length}
              onGiveOwn={() => giveOwn(structuredClone(claim.value))}
              onRemoveOwn={() => onChange(withoutOwnValue(setting, joint))}
            />
          </>
        ) : (
          <button className="unset-value" title="Give this joint a value" onClick={() => giveOwn(info.default ?? 0)}>
            <span className="mono">not set</span>
            <span className="muted">
              {" "}
              · {info.default != null ? `${jointSettingText(info.default)}, the default` : "the robot's own"}
            </span>
          </button>
        )}
      </div>
    </div>
  );
}

/** A field for a joint's value: a number, which can have noise, or any other value as JSON. */
function JointValue({ value, onChange }: { value: unknown; onChange: (value: unknown) => void }) {
  const isNumber = typeof value === "number" || tagOf(value) === "$obj";
  return isNumber ? <NoisyNumber value={value} onChange={onChange} /> : <AnyInput value={value} onChange={onChange} />;
}
