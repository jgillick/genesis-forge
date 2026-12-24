// An actuator or action manager's joints as a table in the middle of the page: what each joint
// ends up with from the patterns its settings are written as, and the selected joint in the inspector
import { KeyboardEvent, ReactNode } from "react";
import type { ManagerData, ParamInfo, Registry, RobotJoint, RobotPreview, SpecData } from "./api";
import { defaultPose, movableJoints } from "./pose";
import { PageTitle } from "./PageTitle";
import { AnyInput, NoisyNumber } from "./inputs";
import { exactPattern, humanize, isPlainObject, nameMatches, tagOf } from "./spec";

// Colours for the patterns, in the order they first appear
const PATTERN_COLOURS = 8;

/** Its arguments that take a value per joint: a dict from joint names or patterns to values. */
export function perJointParams(params: Record<string, ParamInfo>): string[] {
  return Object.entries(params)
    .filter(([, p]) => (p.schema.anyOf ?? [p.schema]).some((v) => v.type === "object" && !v.properties))
    .map(([name]) => name);
}

const patternsIn = (raw: unknown) =>
  (Array.isArray(raw) ? raw : [raw]).filter((p): p is string => typeof p === "string");

/** The joints an actuator manager drives, of the robot's movable ones, by its joint_names. */
function managedJoints(manager: ManagerData, joints: RobotJoint[]): RobotJoint[] {
  const patterns = patternsIn(manager.args.joint_names ?? ".*");
  return joints.filter((j) => patterns.some((p) => nameMatches(p, j.name)));
}

/**
 * The joints a manager's page lists: an actuator manager's own, or for an action manager, those of
 * its actuator manager that its actuator_joints pick.
 */
export function jointsOf(
  manager: ManagerData,
  spec: SpecData,
  registry: Registry | null,
  joints: RobotJoint[],
): RobotJoint[] {
  if (registry?.managers[manager.class]?.type !== "action") return managedJoints(manager, joints);
  const actuators = actuatorsOf(manager, spec);
  const patterns = patternsIn(manager.args.actuator_joints ?? ".*");
  return (actuators ? managedJoints(actuators, joints) : []).filter((j) =>
    patterns.some((p) => nameMatches(p, j.name)),
  );
}

/** The actuator manager an action manager sends its actions through. */
function actuatorsOf(manager: ManagerData, spec: SpecData): ManagerData | undefined {
  const ref = manager.args.actuator_manager;
  const id = isPlainObject(ref) && typeof ref.$ref === "string" ? ref.$ref : null;
  // Without one it uses the environment's, which a spec only has one of to be valid
  return spec.managers.find((m) => (id ? m.id === id : m.class === "ActuatorManager"));
}

/** What an action manager's actions become, by the class it is or extends. */
function actionKind(
  manager: ManagerData,
  registry: Registry | null,
): "within limits" | "position" | "velocity" | "torque" | null {
  const kinds = registry?.managers[manager.class]?.kinds ?? [];
  if (kinds.includes("PositionWithinLimitsActionManager")) return "within limits";
  if (kinds.includes("PositionActionManager")) return "position";
  if (kinds.includes("VelocityActionManager")) return "velocity";
  if (kinds.includes("TorqueActionManager")) return "torque";
  return null;
}

/**
 * What an action of −1 and of 1 asks a joint for, as the action manager works it out:
 * - within limits, the joint's limits (or its limit), narrowed about their middle by
 *   soft_limit_scale_factor, and nothing else;
 * - otherwise scale and offset, then clip. A position manager centres on the default position
 *   unless told not to, keeps to the joint's limits where there's no clip, and narrows
 *   either about its middle by soft_limit_scale_factor. A torque manager without a clip keeps
 *   to its actuators' max_force.
 */
function actionRange(
  manager: ManagerData,
  spec: SpecData,
  registry: Registry | null,
  joint: RobotJoint,
  robotJoints: RobotJoint[],
): [number, number] | null {
  const kind = actionKind(manager, registry);
  const number = (claim: Claim | null, otherwise: number) => {
    const v = claim?.value;
    if (typeof v === "number") return v;
    if (isPlainObject(v) && tagOf(v) === "$obj" && isPlainObject(v.args) && typeof v.args.value === "number")
      return v.args.value;
    return claim ? null : otherwise;
  };
  const pair = (claim: Claim | null) => {
    const v = claim?.value;
    return Array.isArray(v) && v.length === 2 && v.every((n) => typeof n === "number") ? (v as [number, number]) : null;
  };
  const soft = (limits: [number, number] | null): [number, number] | null => {
    if (!limits) return null;
    const factor = typeof manager.args.soft_limit_scale_factor === "number" ? manager.args.soft_limit_scale_factor : 1;
    const mid = (limits[0] + limits[1]) / 2;
    const half = ((limits[1] - limits[0]) / 2) * factor;
    return [mid - half, mid + half];
  };
  const [lower, upper] = joint.limits[0] ?? [null, null];
  const jointLimits: [number, number] | null = lower !== null && upper !== null ? [lower, upper] : null;
  if (kind === "within limits") return soft(pair(claimFor(manager.args.limit, joint.name)) ?? jointLimits);

  const scale = number(claimFor(manager.args.scale, joint.name), 1);
  const centre =
    kind === "position" && manager.args.use_default_offset !== false
      ? (defaultPose(spec, robotJoints)[joint.name] ?? 0)
      : number(claimFor(manager.args.offset, joint.name), 0);
  if (scale === null || centre === null) return null;
  let low = centre - Math.abs(scale);
  let high = centre + Math.abs(scale);
  let bounds = pair(claimFor(manager.args.clip, joint.name));
  if (kind === "position") bounds = soft(bounds ?? jointLimits);
  if (!bounds && kind === "torque") {
    // Without max_force, the simulator's own force range, which only a build knows
    const actuators = actuatorsOf(manager, spec);
    const force = actuators ? number(claimFor(actuators.args.max_force, joint.name), NaN) : NaN;
    if (force !== null && Number.isFinite(force)) bounds = [-Math.abs(force), Math.abs(force)];
  }
  if (bounds) {
    low = Math.min(Math.max(low, bounds[0]), bounds[1]);
    high = Math.min(Math.max(high, bounds[0]), bounds[1]);
  }
  return [low, high];
}

const isPerJoint = (value: unknown): value is Record<string, unknown> => isPlainObject(value) && tagOf(value) === null;

interface Claim {
  /** The pattern that set it, or null where one value is for every joint */
  pattern: string | null;
  value: unknown;
}

/** What a setting gives a joint. As assign_by_pattern does it, the first pattern to match wins. */
function claimFor(value: unknown, joint: string): Claim | null {
  if (value === undefined || value === null) return null;
  if (!isPerJoint(value)) return { pattern: null, value };
  const found = Object.entries(value).find(([pattern]) => nameMatches(pattern, joint));
  return found ? { pattern: found[0], value: found[1] } : null;
}

/** A value in a few characters, like "20", "20 ±0.02" or "−1 – 1". */
function jointSettingText(value: unknown): string {
  const num = (v: unknown) => (typeof v === "number" ? String(Number(v.toPrecision(4))).replace("-", "−") : "…");
  if (typeof value === "number") return num(value);
  if (Array.isArray(value) && value.length === 2) return `${num(value[0])} – ${num(value[1])}`;
  if (isPlainObject(value) && tagOf(value) === "$obj" && isPlainObject(value.args)) {
    return `${num(value.args.value)} ±${num(value.args.noise)}`;
  }
  return "…";
}

/** Each pattern's colour, the same in every column, so a pattern can be followed across them. */
function patternColours(manager: ManagerData, columns: string[]): Map<string, number> {
  const colours = new Map<string, number>();
  for (const column of columns) {
    const value = manager.args[column];
    if (!isPerJoint(value)) continue;
    for (const pattern of Object.keys(value)) {
      if (!colours.has(pattern)) colours.set(pattern, colours.size % PATTERN_COLOURS);
    }
  }
  return colours;
}

const limits = (joint: RobotJoint) => {
  const [low, high] = joint.limits[0] ?? [null, null];
  return low === null && high === null ? "none" : jointSettingText([low ?? -Infinity, high ?? Infinity]);
};

/** A column worked out from the settings rather than one of them, like what an action asks for. */
export interface DerivedColumn {
  title: string;
  tip: string;
  cell: (joint: RobotJoint) => ReactNode;
}

/** What an action manager's table works out for each joint: what an action of ±1 asks it for. */
export function actionColumns(
  manager: ManagerData,
  spec: SpecData,
  registry: Registry | null,
  preview: RobotPreview | null,
): DerivedColumn[] {
  if (registry?.managers[manager.class]?.type !== "action" || !preview) return [];
  const kind = actionKind(manager, registry);
  if (!kind) return [];
  const what = kind === "velocity" ? "Velocity" : kind === "torque" ? "Torque" : "Target";
  return [
    {
      title: `${what} at ±1`,
      tip:
        kind === "within limits"
          ? "What an action from −1 to 1 asks this joint for: its limits, narrowed by soft_limit_scale_factor"
          : "What an action from −1 to 1 asks this joint for, after its scale, offset and clip",
      cell: (joint) => {
        const range = actionRange(manager, spec, registry, joint, movableJoints(preview));
        return range ? jointSettingText(range) : <span className="faint">…</span>;
      },
    },
  ];
}

// Shown even when not set, since every joint gets them: where the pose starts, and how far an action goes
const ALWAYS_SHOWN = new Set(["default_pos", "scale"]);

interface JointTableProps {
  title: string;
  manager: ManagerData;
  params: Record<string, ParamInfo>;
  /** The joints it lists, or null while the robot's loading */
  joints: RobotJoint[] | null;
  /** What it's called when there are none, like "Its joint names match none of the robot's joints." */
  empty: string;
  derived: DerivedColumn[];
  switcher?: ReactNode;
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
  const managed = joints ?? [];
  const columns = perJointParams(params).filter((name) => ALWAYS_SHOWN.has(name) || name in manager.args);
  const colours = patternColours(manager, columns);

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const names = managed.map((j) => j.name);
    const at = selected ? names.indexOf(selected) : -1;
    const next = e.key === "ArrowDown" ? Math.min(at + 1, names.length - 1) : Math.max(at - 1, 0);
    if (names[next]) onSelect(names[next]);
  };

  return (
    <div className="item-page">
      <header className="item-page-head">
        <PageTitle
          title={title}
          count={joints ? `${managed.length} joint${managed.length === 1 ? "" : "s"}` : "…"}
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
      {!joints ? (
        <p className="muted item-empty">Loading the robot's joints…</p>
      ) : !managed.length ? (
        <p className="muted item-empty">{empty}</p>
      ) : (
        <table className="item-table joint-table" role="grid" tabIndex={0} aria-label={title} onKeyDown={onKeyDown}>
          <thead>
            <tr>
              <th>Joint</th>
              <th className="num" title="Where it can move, from the robot's file">
                Limits
              </th>
              {columns.map((c) => (
                <th key={c} className="num">
                  {c === "default_pos" ? "Default" : humanize(c)}
                </th>
              ))}
              {derived.map((d) => (
                <th key={d.title} className="num derived" title={d.tip}>
                  {d.title}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {managed.map((joint) => (
              <tr
                key={joint.name}
                className={joint.name === selected ? "selected" : undefined}
                aria-selected={joint.name === selected}
                onClick={() => onSelect(joint.name)}
              >
                <td className="mono">{joint.name}</td>
                <td className="num faint">{limits(joint)}</td>
                {columns.map((c) => {
                  const claim = claimFor(manager.args[c], joint.name);
                  const unset =
                    params[c].default != null
                      ? `Not set, so ${jointSettingText(params[c].default)}`
                      : "Not set, so the robot's own";
                  return (
                    <td
                      key={c}
                      className="num"
                      title={
                        claim ? (claim.pattern === null ? "Set for every joint" : `Set by ${claim.pattern}`) : unset
                      }
                    >
                      {claim ? (
                        <>
                          {claim.pattern !== null && <span className={`pattern-mark p${colours.get(claim.pattern)}`} />}
                          {jointSettingText(claim.value)}
                        </>
                      ) : params[c].default != null ? (
                        <span className="faint">{jointSettingText(params[c].default)}</span>
                      ) : (
                        <span className="faint">—</span>
                      )}
                    </td>
                  );
                })}
                {derived.map((d) => (
                  <td key={d.title} className="num derived">
                    {d.cell(joint)}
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

interface JointInspectorProps {
  manager: ManagerData;
  params: Record<string, ParamInfo>;
  /** The joints its page lists, or null while the robot's loading */
  joints: RobotJoint[] | null;
  joint: string;
  /** The page it's on, like "Actuators", to go back to */
  title: string;
  onBack: () => void;
  onChange: (args: Record<string, unknown>) => void;
}

/**
 * One joint's settings. A value is written for a pattern, so changing it changes every joint the
 * pattern sets; "Only this joint" gives the joint a value of its own instead.
 */
export function JointInspector({ manager, params, joints, joint, title, onBack, onChange }: JointInspectorProps) {
  const info = joints?.find((j) => j.name === joint);
  const managed = (joints ?? []).map((j) => j.name);
  const own = exactPattern(joint);
  const set = (param: string, value: unknown) => onChange({ ...manager.args, [param]: value });

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <button className="link-button crumb" onClick={onBack}>
          {title} ›
        </button>
        <h2 className="mono">{joint}</h2>
        {info && (
          <p className="doc">
            A {info.type} joint{info.limits[0] ? `, limits ${limits(info)}` : ""}. A value is written for a pattern, so
            changing it changes every joint the pattern sets.
          </p>
        )}
      </header>
      {perJointParams(params).map((param) => {
        const value = manager.args[param];
        const claim = claimFor(value, joint);
        const sharedWith = claim ? managed.filter((name) => claimFor(value, name)?.pattern === claim.pattern) : [];
        // Writing into the value that sets it: the pattern's, or the one for every joint
        const write = (next: unknown) =>
          set(param, claim && claim.pattern !== null && isPerJoint(value) ? { ...value, [claim.pattern]: next } : next);
        // A value of its own goes first, since the first pattern to match a joint wins
        const giveOwn = (next: unknown) =>
          set(param, {
            [own]: next,
            ...(isPerJoint(value) ? value : value === undefined || value === null ? {} : { ".*": value }),
          });
        const removeOwn = () => {
          const { [own]: _, ...rest } = value as Record<string, unknown>;
          const keys = Object.keys(rest);
          // One value for every joint is written as just the value
          if (keys.length === 1 && keys[0] === ".*") set(param, rest[".*"]);
          else if (keys.length) set(param, rest);
          else {
            const { [param]: __, ...args } = manager.args;
            onChange(args);
          }
        };
        const isOwn = claim?.pattern === own || claim?.pattern === joint;
        return (
          <div key={param} className="param joint-param">
            <div className="param-name" title={params[param].doc ?? param}>
              <span>{param === "default_pos" ? "Default position" : humanize(param)}</span>
            </div>
            <div className="param-value">
              {claim ? (
                <>
                  <JointValue value={claim.value} onChange={write} />
                  <span className="joint-source muted small">
                    {isOwn ? (
                      <>
                        This joint's own.{" "}
                        <button className="link-button" onClick={removeOwn}>
                          Remove
                        </button>
                      </>
                    ) : (
                      <>
                        {claim.pattern === null ? (
                          "For every joint"
                        ) : (
                          <>
                            From <span className="mono">{claim.pattern}</span>
                          </>
                        )}
                        {sharedWith.length > 1 &&
                          `, with ${sharedWith.length - 1} other joint${sharedWith.length > 2 ? "s" : ""}`}
                        .{" "}
                        {sharedWith.length > 1 && (
                          <button className="link-button" onClick={() => giveOwn(structuredClone(claim.value))}>
                            Only this joint
                          </button>
                        )}
                      </>
                    )}
                  </span>
                </>
              ) : (
                <button
                  className="unset-value"
                  title="Give this joint a value"
                  onClick={() => giveOwn(params[param].default ?? 0)}
                >
                  <span className="mono">not set</span>
                  <span className="muted">
                    {" "}
                    ·{" "}
                    {params[param].default != null
                      ? `${jointSettingText(params[param].default)}, the default`
                      : "the robot's own"}
                  </span>
                </button>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}

/** A joint's value: a number, which can have noise, or anything else as JSON. */
function JointValue({ value, onChange }: { value: unknown; onChange: (v: unknown) => void }) {
  const numeric = typeof value === "number" || (isPlainObject(value) && tagOf(value) === "$obj");
  return numeric ? <NoisyNumber value={value} onChange={onChange} /> : <AnyInput value={value} onChange={onChange} />;
}
