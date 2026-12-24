// A table of the joints an actuator or action manager controls, in the middle of the page, and the
// inspector for the selected joint. Settings are written for name patterns, so the table shows
// the value each joint gets.
import { KeyboardEvent, ReactNode } from "react";
import type { ManagerData, ParamInfo, Registry, RobotJoint, RobotPreview, SpecData } from "../shared/api";
import { defaultPose, movableJoints } from "../robot/pose";
import { PageTitle } from "../builder/PageTitle";
import { AnyInput, NoisyNumber } from "../forms/inputs";
import { exactPattern, humanize, isPlainObject, managerType, nameMatches, tagOf } from "../shared/spec";

// How many pattern colours styles.css has. After that many patterns, the colours repeat.
const PATTERN_COLOURS = 8;
const ALL_JOINTS = ".*";

type Range = [low: number, high: number];

/** The arguments that take a value per joint, as a dict from joint names or patterns to values. */
export function perJointParams(params: Record<string, ParamInfo>): string[] {
  const takesDict = ({ schema }: ParamInfo) => {
    const variants = schema.anyOf ?? [schema];
    return variants.some((variant) => variant.type === "object" && !variant.properties);
  };
  return Object.keys(params).filter((name) => takesDict(params[name]));
}

/** The joints whose names match a setting: one pattern or a list of them. It's every joint if not set. */
function matchingJoints(setting: unknown, joints: RobotJoint[]): RobotJoint[] {
  const listed = Array.isArray(setting) ? setting : [setting ?? ALL_JOINTS];
  const patterns = listed.filter((pattern): pattern is string => typeof pattern === "string");
  return joints.filter((joint) => patterns.some((pattern) => nameMatches(pattern, joint.name)));
}

/**
 * The joints a manager's page lists. For an actuator manager, that's the joints it drives. For an
 * action manager, it's the ones it picks from its actuator manager's joints.
 */
export function jointsOf(
  manager: ManagerData,
  spec: SpecData,
  registry: Registry | null,
  joints: RobotJoint[],
): RobotJoint[] {
  const isAction = managerType(registry, manager) === "action";
  if (!isAction) return matchingJoints(manager.args.joint_names, joints);
  const actuators = actuatorsOf(manager, spec);
  const actuatorJoints = actuators ? matchingJoints(actuators.args.joint_names, joints) : [];
  return matchingJoints(manager.args.actuator_joints, actuatorJoints);
}

/** The actuator manager an action manager sends its actions through. */
function actuatorsOf(manager: ManagerData, spec: SpecData): ManagerData | undefined {
  const ref = manager.args.actuator_manager;
  const id = isPlainObject(ref) && typeof ref.$ref === "string" ? ref.$ref : null;
  if (id) return spec.managers.find((other) => other.id === id);
  // Without a reference, it uses the spec's only actuator manager
  return spec.managers.find((other) => other.class === "ActuatorManager");
}

type ActionKind = "within limits" | "position" | "velocity" | "torque";

// The kind of action each class sends. A class that extends one of these sends the same kind.
const ACTION_KINDS: [className: string, kind: ActionKind][] = [
  // This comes before PositionActionManager, which it extends
  ["PositionWithinLimitsActionManager", "within limits"],
  ["PositionActionManager", "position"],
  ["VelocityActionManager", "velocity"],
  ["TorqueActionManager", "torque"],
];

/** What an action manager's actions set on the joints, or null if the studio doesn't know its class. */
function actionKind(manager: ManagerData, registry: Registry | null): ActionKind | null {
  const classNames = registry?.managers[manager.class]?.kinds ?? [];
  const match = ACTION_KINDS.find(([className]) => classNames.includes(className));
  return match ? match[1] : null;
}

/** A setting's number for a joint: `otherwise` if it isn't set, or null if it isn't a number. */
function claimedNumber<Fallback>(claim: Claim | null, otherwise: Fallback): number | Fallback | null {
  if (!claim) return otherwise;
  const { value } = claim;
  if (typeof value === "number") return value;
  const noisy = noisyArgs(value);
  return typeof noisy?.value === "number" ? noisy.value : null;
}

/** A setting's range for a joint, or null if it isn't set or isn't a range. */
function claimedRange(claim: Claim | null): Range | null {
  const value = claim?.value;
  const isRange = Array.isArray(value) && value.length === 2 && value.every((end) => typeof end === "number");
  return isRange ? (value as Range) : null;
}

/** A range made narrower around its middle, by the manager's soft_limit_scale_factor. */
function applySoftLimit(range: Range | null, manager: ManagerData): Range | null {
  if (!range) return null;
  const [low, high] = range;
  const setting = manager.args.soft_limit_scale_factor;
  const factor = typeof setting === "number" ? setting : 1;
  const middle = (low + high) / 2;
  const halfWidth = ((high - low) / 2) * factor;
  return [middle - halfWidth, middle + halfWidth];
}

const clamp = (value: number, [low, high]: Range) => Math.min(Math.max(value, low), high);

/** The range of an actuator's max_force, both ways. Null if the spec doesn't set it. */
function forceLimits(manager: ManagerData, spec: SpecData, joint: RobotJoint): Range | null {
  const actuators = actuatorsOf(manager, spec);
  // Without max_force, the simulator's own force range applies, which only a build knows
  const maxForce = claimedNumber(claimFor(actuators?.args.max_force, joint.name), null);
  const isKnown = maxForce !== null && Number.isFinite(maxForce);
  return isKnown ? [-Math.abs(maxForce), Math.abs(maxForce)] : null;
}

/**
 * What an action of −1 and an action of 1 ask a joint for, or null if the spec doesn't say. This
 * follows the action managers' own code:
 * - PositionWithinLimitsActionManager uses its limit setting, or else the joint's limits, made
 *   narrower by soft_limit_scale_factor. Nothing else changes the range.
 * - The others apply scale, then offset, then clip.
 * - A position manager's offset is the default position, unless use_default_offset is false. Its
 *   clip is the joint's limits if not set, and soft_limit_scale_factor makes it narrower.
 * - A torque manager's clip is its actuators' max_force if not set.
 */
function actionRange(
  manager: ManagerData,
  spec: SpecData,
  registry: Registry | null,
  joint: RobotJoint,
  robotJoints: RobotJoint[],
): Range | null {
  const kind = actionKind(manager, registry);
  const claimOf = (param: string) => claimFor(manager.args[param], joint.name);
  const [lower, upper] = joint.limits[0] ?? [null, null];
  const jointLimits: Range | null = lower !== null && upper !== null ? [lower, upper] : null;
  if (kind === "within limits") {
    return applySoftLimit(claimedRange(claimOf("limit")) ?? jointLimits, manager);
  }

  const scale = claimedNumber(claimOf("scale"), 1);
  const usesDefaultPose = kind === "position" && manager.args.use_default_offset !== false;
  const offset = usesDefaultPose
    ? (defaultPose(spec, robotJoints)[joint.name] ?? 0)
    : claimedNumber(claimOf("offset"), 0);
  if (scale === null || offset === null) return null;

  let clip = claimedRange(claimOf("clip"));
  if (kind === "position") clip = applySoftLimit(clip ?? jointLimits, manager);
  if (kind === "torque") clip = clip ?? forceLimits(manager, spec, joint);
  const low = offset - Math.abs(scale);
  const high = offset + Math.abs(scale);
  return clip ? [clamp(low, clip), clamp(high, clip)] : [low, high];
}

/** Whether a setting is a dict from joint names or patterns to values, rather than one value. */
const isPerJoint = (value: unknown): value is Record<string, unknown> => isPlainObject(value) && tagOf(value) === null;

/** The value and noise of a number with noise, or null for anything else. */
function noisyArgs(value: unknown): Record<string, unknown> | null {
  const isObject = isPlainObject(value) && tagOf(value) === "$obj";
  return isObject && isPlainObject(value.args) ? value.args : null;
}

/** The value a setting gives a joint. */
interface Claim {
  /** The pattern the value is written for, or null if one value is for every joint */
  pattern: string | null;
  value: unknown;
}

/** What a setting gives a joint. The first pattern that matches wins, as in assign_by_pattern. */
function claimFor(setting: unknown, joint: string): Claim | null {
  if (setting === undefined || setting === null) return null;
  const hasPatterns = isPerJoint(setting);
  if (!hasPatterns) return { pattern: null, value: setting };
  const found = Object.entries(setting).find(([pattern]) => nameMatches(pattern, joint));
  if (!found) return null;
  const [pattern, value] = found;
  return { pattern, value };
}

const SETTING_DIGITS = 4;

function numberText(value: unknown): string {
  if (typeof value !== "number") return "…";
  const rounded = Number(value.toPrecision(SETTING_DIGITS));
  return String(rounded).replace("-", "−");
}

/** A value in a few characters, like "20", "20 ±0.02" or "−1 – 1". */
function jointSettingText(value: unknown): string {
  if (typeof value === "number") return numberText(value);
  const isPair = Array.isArray(value) && value.length === 2;
  if (isPair) return `${numberText(value[0])} – ${numberText(value[1])}`;
  const noisy = noisyArgs(value);
  if (noisy) return `${numberText(noisy.value)} ±${numberText(noisy.noise)}`;
  return "…";
}

/** A colour number for each pattern. A pattern has the same colour in every column. */
function patternColours(manager: ManagerData, columns: string[]): Map<string, number> {
  const settings = columns.map((column) => manager.args[column]);
  // A Set keeps each pattern once, in the order they first appear
  const patterns = new Set(settings.filter(isPerJoint).flatMap((setting) => Object.keys(setting)));
  return new Map([...patterns].map((pattern, index) => [pattern, index % PATTERN_COLOURS]));
}

/** A joint's limits as text, like "−1 – 1", or "none". */
function limitsText(joint: RobotJoint): string {
  const [low, high] = joint.limits[0] ?? [null, null];
  if (low === null && high === null) return "none";
  return jointSettingText([low ?? -Infinity, high ?? Infinity]);
}

/** A column that's calculated from the settings, like what an action asks a joint for. */
export interface DerivedColumn {
  title: string;
  /** What the column shows, as its heading's tooltip */
  tip: string;
  cell: (joint: RobotJoint) => ReactNode;
}

const ACTION_COLUMN_TITLES: Record<ActionKind, string> = {
  "within limits": "Target at ±1",
  position: "Target at ±1",
  velocity: "Velocity at ±1",
  torque: "Torque at ±1",
};

/** The calculated column in an action manager's table: what an action of ±1 asks each joint for. */
export function actionColumns(
  manager: ManagerData,
  spec: SpecData,
  registry: Registry | null,
  preview: RobotPreview | null,
): DerivedColumn[] {
  const isAction = managerType(registry, manager) === "action";
  const kind = actionKind(manager, registry);
  if (!isAction || !preview || !kind) return [];
  const tip =
    kind === "within limits"
      ? "What an action from −1 to 1 asks this joint for: its limits, narrowed by soft_limit_scale_factor"
      : "What an action from −1 to 1 asks this joint for, after its scale, offset and clip";
  const cell = (joint: RobotJoint) => {
    const range = actionRange(manager, spec, registry, joint, movableJoints(preview));
    return range ? jointSettingText(range) : <span className="faint">…</span>;
  };
  return [{ title: ACTION_COLUMN_TITLES[kind], tip, cell }];
}

// These columns show even if the spec doesn't set them, because they affect every joint: its
// starting position, and how far an action moves it
const ALWAYS_SHOWN = new Set(["default_pos", "scale"]);

interface JointTableProps {
  title: string;
  manager: ManagerData;
  /** The arguments of the manager's class */
  params: Record<string, ParamInfo>;
  /** The joints to list, or null while the robot is loading */
  joints: RobotJoint[] | null;
  /** The message to show if there are no joints */
  empty: string;
  /** Calculated columns, which go after the settings */
  derived: DerivedColumn[];
  /** A menu of the other managers, for the title */
  switcher?: ReactNode;
  /** The name of the selected joint. Null means the manager's own settings are selected. */
  selected: string | null;
  onSelect: (joint: string | null) => void;
}

export function JointTable({
  title,
  manager,
  params,
  joints,
  empty,
  derived,
  switcher,
  selected,
  onSelect,
}: JointTableProps) {
  const listed = joints ?? [];
  const columns = perJointParams(params).filter((name) => ALWAYS_SHOWN.has(name) || name in manager.args);
  const colours = patternColours(manager, columns);
  const count = joints ? `${listed.length} joint${listed.length === 1 ? "" : "s"}` : "…";

  // The up and down arrow keys select the row above or below
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const names = listed.map((joint) => joint.name);
    const index = selected ? names.indexOf(selected) : -1;
    const lastIndex = names.length - 1;
    const nextIndex = event.key === "ArrowDown" ? Math.min(index + 1, lastIndex) : Math.max(index - 1, 0);
    const nextName = names[nextIndex];
    if (nextName) onSelect(nextName);
  };

  return (
    <div className="item-page">
      <header className="item-page-head">
        <PageTitle
          title={title}
          count={count}
          managerId={manager.id}
          managerClass={manager.class}
          selected={!selected}
          onSettings={() => onSelect(null)}
          switcher={switcher}
        />
        {colours.size > 0 && (
          <div
            className="pattern-legend"
            title="The patterns the values are written for, coloured as they are in the table"
          >
            {[...colours].map(([pattern, colour]) => (
              <span key={pattern} className="mono">
                <span className={`pattern-mark p${colour}`} />
                {pattern}
              </span>
            ))}
          </div>
        )}
      </header>
      {!joints && <p className="muted item-empty">Loading the robot's joints…</p>}
      {joints && !joints.length && <p className="muted item-empty">{empty}</p>}
      {listed.length > 0 && (
        <table className="item-table joint-table" role="grid" tabIndex={0} aria-label={title} onKeyDown={onKeyDown}>
          <thead>
            <tr>
              <th>Joint</th>
              <th className="num" title="Where it can move, from the robot's file">
                Limits
              </th>
              {columns.map((param) => (
                <th key={param} className="num">
                  {param === "default_pos" ? "Default" : humanize(param)}
                </th>
              ))}
              {derived.map((column) => (
                <th key={column.title} className="num derived" title={column.tip}>
                  {column.title}
                </th>
              ))}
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
                {derived.map((column) => (
                  <td key={column.title} className="num derived">
                    {column.cell(joint)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

interface SettingCellProps {
  /** What the setting gives the joint, or null if it gives it nothing */
  claim: Claim | null;
  /** The value the joint gets if the setting gives it nothing */
  defaultValue: unknown;
  colours: Map<string, number>;
}

/** A joint's value for one setting, with a mark in the colour of the pattern that set it. */
function SettingCell({ claim, defaultValue, colours }: SettingCellProps) {
  if (!claim) {
    const hasDefault = defaultValue != null;
    return (
      <td
        className="num"
        title={hasDefault ? `Not set, so ${jointSettingText(defaultValue)}` : "Not set, so the robot's own"}
      >
        <span className="faint">{hasDefault ? jointSettingText(defaultValue) : "—"}</span>
      </td>
    );
  }
  const { pattern, value } = claim;
  return (
    <td className="num" title={pattern === null ? "Set for every joint" : `Set by ${pattern}`}>
      {pattern !== null && <span className={`pattern-mark p${colours.get(pattern)}`} />}
      {jointSettingText(value)}
    </td>
  );
}

interface JointInspectorProps {
  manager: ManagerData;
  /** The arguments of the manager's class */
  params: Record<string, ParamInfo>;
  /** The joints the manager's page lists, or null while the robot is loading */
  joints: RobotJoint[] | null;
  /** The name of the joint to edit */
  joint: string;
  /** The title of the manager's page, like "Actuators", for the link back to it */
  title: string;
  onBack: () => void;
  onChange: (args: Record<string, unknown>) => void;
}

/**
 * One joint's settings. A value is written for a pattern, so changing it changes every joint the
 * pattern matches. "Only this joint" gives the joint its own value instead.
 */
export function JointInspector({ manager, params, joints, joint, title, onBack, onChange }: JointInspectorProps) {
  const info = joints?.find(({ name }) => name === joint);
  const jointNames = (joints ?? []).map(({ name }) => name);

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <button className="link-button crumb" onClick={onBack}>
          {title} ›
        </button>
        <h2 className="mono">{joint}</h2>
        {info && (
          <p className="doc">
            A {info.type} joint{info.limits[0] ? `, limits ${limitsText(info)}` : ""}. A value is written for a pattern,
            so changing it changes every joint the pattern sets.
          </p>
        )}
      </header>
      {perJointParams(params).map((param) => (
        <JointParam
          key={param}
          name={param}
          info={params[param]}
          setting={manager.args[param]}
          joint={joint}
          jointNames={jointNames}
          onChange={(setting) => onChange({ ...manager.args, [param]: setting })}
          onRemove={() => {
            const { [param]: _, ...otherArgs } = manager.args;
            onChange(otherArgs);
          }}
        />
      ))}
    </div>
  );
}

/** A setting as a dict from patterns to values. One value for every joint becomes ".*". */
function asPatterns(setting: unknown): Record<string, unknown> {
  if (setting === undefined || setting === null) return {};
  return isPerJoint(setting) ? setting : { [ALL_JOINTS]: setting };
}

interface JointParamProps {
  name: string;
  info: ParamInfo;
  /** The setting as the spec has it, for all the joints */
  setting: unknown;
  joint: string;
  /** The names of all the joints the manager's page lists */
  jointNames: string[];
  onChange: (setting: unknown) => void;
  /** Take the setting out of the spec */
  onRemove: () => void;
}

/** One setting's value for a joint, and where the value comes from. */
function JointParam({ name, info, setting, joint, jointNames, onChange, onRemove }: JointParamProps) {
  const claim = claimFor(setting, joint);
  const ownPattern = exactPattern(joint);

  // Changes the value for every joint that shares it
  const writeShared = (value: unknown) => {
    const pattern = claim?.pattern ?? null;
    const hasPatterns = pattern !== null && isPerJoint(setting);
    onChange(hasPatterns ? { ...setting, [pattern]: value } : value);
  };
  // The joint's own value goes first, because the first pattern that matches a joint wins
  const giveOwn = (value: unknown) => onChange({ [ownPattern]: value, ...asPatterns(setting) });
  const removeOwn = () => {
    const { [ownPattern]: _, [joint]: __, ...others } = asPatterns(setting);
    const patterns = Object.keys(others);
    if (!patterns.length) {
      onRemove();
      return;
    }
    // One value for every joint is written without a pattern
    const isForAll = patterns.length === 1 && patterns[0] === ALL_JOINTS;
    onChange(isForAll ? others[ALL_JOINTS] : others);
  };

  return (
    <div className="param joint-param">
      <div className="param-name" title={info.doc ?? name}>
        <span>{name === "default_pos" ? "Default position" : humanize(name)}</span>
      </div>
      <div className="param-value">
        {claim ? (
          <>
            <JointValue value={claim.value} onChange={writeShared} />
            <ValueSource
              claim={claim}
              isOwn={claim.pattern === ownPattern || claim.pattern === joint}
              sharedCount={jointNames.filter((other) => claimFor(setting, other)?.pattern === claim.pattern).length}
              onGiveOwn={() => giveOwn(structuredClone(claim.value))}
              onRemoveOwn={removeOwn}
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
function ValueSource({ claim, isOwn, sharedCount, onGiveOwn, onRemoveOwn }: ValueSourceProps) {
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

/** A field for a joint's value: a number, which can have noise, or any other value as JSON. */
function JointValue({ value, onChange }: { value: unknown; onChange: (value: unknown) => void }) {
  const isNumber = typeof value === "number" || tagOf(value) === "$obj";
  return isNumber ? <NoisyNumber value={value} onChange={onChange} /> : <AnyInput value={value} onChange={onChange} />;
}
