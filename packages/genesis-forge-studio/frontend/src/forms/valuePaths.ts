// What a value's path says about it that its schema doesn't

/** The kind of names a value holds. Its schema only says that they're strings, so this goes by its path. */
export function namesKindAt(path: string): "joint" | "link" | null {
  const isJoints = /(^|\.)(joint_names?|actuator_joints)$/.test(path);
  if (isJoints) return "joint";
  const isLinks = /(^|\.)links?_names?$/.test(path);
  return isLinks ? "link" : null;
}

/** Whether the value at a path lists the links that a URDF robot keeps separate. */
export const isKeptLinksPath = (path: string) => /(^|\.)links_to_keep$/.test(path);

/** Whether the value at a path is a time step in seconds. Its field shows the rate in Hz too. */
export const isTimeStep = (path: string) => /(^|\.)dt$/.test(path);

/** The arguments whose numbers have names, by how many numbers they have and a pattern for their name */
const TUPLE_AXES = [
  { length: 4, names: /quat|rotation/, axes: ["w", "x", "y", "z"] },
  { length: 3, names: /pos|lookat|offset|gravity|euler|vel|direction|target/, axes: ["x", "y", "z"] },
  { length: 2, names: /^res(olution)?$/, axes: ["w", "h"] },
  { length: 2, names: /^(center|size|subterrain_size)$/, axes: ["x", "y"] },
  {
    length: 2,
    names: /range|clip|limit|delay|force|torque|increment|^([xyz]|roll|pitch|yaw|heading)$|^(lin|ang)_vel_[xyz]$/,
    axes: ["min", "max"],
  },
];

/**
 * The name of each number of a vector, like x, y and z for a position, or the min and max of a range. Null if they have
 * none.
 */
export function tupleAxes(path: string, length: number): string[] | null {
  const lastPart = path.slice(path.lastIndexOf(".") + 1);
  const name = lastPart.replace(/\[\d+\]$/, "");
  const known = TUPLE_AXES.find((entry) => entry.length === length && entry.names.test(name));
  return known?.axes ?? null;
}
