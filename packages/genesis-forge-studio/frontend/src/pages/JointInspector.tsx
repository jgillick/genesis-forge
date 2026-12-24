import { useBuilder } from "../builder/BuilderContext";
import { managerTitle } from "../builder/purposes";
import type { ManagerData } from "../shared/api";
import { filterKeys } from "../shared/json";
import { JointParam } from "./JointParam";
import { perJointParams } from "./joints";
import { limitsText } from "./jointText";
import { useManagerJoints } from "./useManagerJoints";

interface JointInspectorProps {
  manager: ManagerData;
  /** The name of the joint to edit */
  joint: string;
}

/**
 * One joint's settings. A value is written for a pattern, so changing it changes every joint the
 * pattern matches. "Only this joint" gives the joint its own value instead.
 */
export function JointInspector({ manager, joint }: JointInspectorProps) {
  const { spec, registry, edit, select } = useBuilder();
  const joints = useManagerJoints(manager) ?? [];
  const info = joints.find(({ name }) => name === joint);
  const params = registry?.managers[manager.class]?.params ?? {};

  /** Change a setting, or take it out of the spec if it's undefined. */
  const setParam = (name: string, setting: unknown) => {
    const args =
      setting === undefined
        ? filterKeys(manager.args, (other) => other !== name)
        : { ...manager.args, [name]: setting };
    const index = spec.managers.indexOf(manager);
    edit((draft) => {
      draft.managers[index].args = args;
    });
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <button className="link-button crumb" onClick={() => select({ kind: "manager", id: manager.id })}>
          {managerTitle(spec, registry, manager).title} ›
        </button>
        <h2 className="mono">{joint}</h2>
        {info && (
          <p className="doc">
            A {info.type} joint{info.limits[0] ? `, limits ${limitsText(info)}` : ""}. A value is written for a pattern,
            so changing it changes every joint the pattern sets.
          </p>
        )}
      </header>
      {perJointParams(params).map((name) => (
        <JointParam
          key={name}
          name={name}
          info={params[name]}
          setting={manager.args[name]}
          joint={joint}
          jointNames={joints.map((other) => other.name)}
          onChange={(setting) => setParam(name, setting)}
        />
      ))}
    </div>
  );
}
