// The page of an actuator or action manager: a table of the joints it controls. Settings are
// written for name patterns, so the table shows the value each joint gets.
import { useBuilder } from "../builder/BuilderContext";
import type { OpenManager } from "../builder/layout";
import { PageTitle } from "../builder/PageTitle";
import { managerTitle } from "../builder/purposes";
import { humanize } from "../shared/words";
import { actionColumn } from "./actionRange";
import { claimFor } from "./jointClaims";
import { perJointParams } from "./joints";
import { limitsText } from "./jointText";
import { patternColours } from "./patternColours";
import { PatternLegend } from "./PatternLegend";
import { rowArrowKeys } from "./rowArrowKeys";
import { SettingCell } from "./SettingCell";
import { useManagerJoints } from "./useManagerJoints";

// These columns show even if the spec doesn't set them, because they affect every joint: its
// starting position, and how far an action moves it
const ALWAYS_SHOWN = new Set(["default_pos", "scale"]);

interface JointTableProps {
  open: OpenManager;
  /** Open a joint, or the manager's own settings for null */
  onSelect: (joint: string | null) => void;
}

export function JointTable({ open, onSelect }: JointTableProps) {
  const { spec, registry, preview } = useBuilder();
  const { manager, info, item: selected } = open;
  const joints = useManagerJoints(manager);
  const listed = joints ?? [];
  const params = info?.params ?? {};
  const columns = perJointParams(params).filter((name) => ALWAYS_SHOWN.has(name) || name in manager.args);
  const action = actionColumn(manager, spec, registry, preview);
  const colours = patternColours(manager, columns);
  const count = joints ? `${listed.length} joint${listed.length === 1 ? "" : "s"}` : "…";
  const noJointsNote =
    info?.type === "action"
      ? "It picks none of its actuator manager's joints."
      : "Its joint names match none of the robot's joints.";
  const jointNames = listed.map((joint) => joint.name);

  return (
    <div className="item-page">
      <header className="item-page-head">
        <PageTitle manager={manager} count={count} selected={!selected} onSettings={() => onSelect(null)} />
        {colours.size > 0 && <PatternLegend colours={colours} />}
      </header>
      {!joints && <p className="muted item-empty">Loading the robot's joints…</p>}
      {joints && !joints.length && <p className="muted item-empty">{noJointsNote}</p>}
      {listed.length > 0 && (
        <table
          className="item-table joint-table"
          role="grid"
          tabIndex={0}
          aria-label={managerTitle(spec, registry, manager).title}
          onKeyDown={rowArrowKeys(jointNames, selected, onSelect)}
        >
          <thead>
            <tr>
              <th>Joint</th>
              <th className="num" title="Where it can move, from the robot's file">
                Limits
              </th>
              {columns.map((param) => (
                <th key={param} className="num">
                  {param === "default_pos" ? "Position" : humanize(param)}
                </th>
              ))}
              {action && (
                <th className="num derived" title={action.tip}>
                  {action.title}
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {listed.map((joint) => (
              <tr
                key={joint.name}
                className={joint.name === selected ? "selected" : undefined}
                aria-selected={joint.name === selected}
                onClick={() => onSelect(joint.name)}
              >
                <td className="mono">{joint.name}</td>
                <td className="num faint">{limitsText(joint)}</td>
                {columns.map((param) => (
                  <SettingCell
                    key={param}
                    claim={claimFor(manager.args[param], joint.name)}
                    defaultValue={params[param].default}
                    colours={colours}
                  />
                ))}
                {action && <td className="num derived">{action.textFor(joint) ?? <span className="faint">…</span>}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
