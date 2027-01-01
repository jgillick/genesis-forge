// Names from the code as words to read
import type { ObjectData } from "./api";

/** A group of objects as words, like "30 Boxes" or "a Sphere". */
export function objectsLabel(objects: ObjectData): string {
  const { shape, count = 1 } = objects;
  if (count === 1) return `a ${shape}`;
  const plural = shape === "Box" ? "es" : "s";
  return `${count} ${shape}${plural}`;
}

/** The first sentence of a docstring, as plain text without the full stop. */
export function aboutOf(doc: string | null | undefined): string {
  const firstParagraph = (doc ?? "").split(/\n\s*\n/)[0];
  // A role like :class:`~module.Name` becomes module.Name
  const withoutRoles = firstParagraph.replace(/:\w+:`~?([^`]+)`/g, "$1");
  const plainText = withoutRoles.replace(/\s+/g, " ").replace(/`/g, "").trim();
  const firstSentence = plainText.split(/(?<=\.)\s/)[0];
  return firstSentence.replace(/\.$/, "");
}

/** The module in a function's full name, like "rewards" in "rewards.base_height". Empty if it has none. */
export function moduleOf(functionName: string): string {
  const lastDot = functionName.lastIndexOf(".");
  return lastDot === -1 ? "" : functionName.slice(0, lastDot);
}

/** The last part of a path, which has backslashes when the studio runs on Windows. Empty for a drive's root. */
export function fileName(path: string): string {
  return path.split(/[\\/]/).pop() ?? "";
}

// Words in argument names that read better spelled out
const WORDS: Record<string, string> = {
  pos: "position",
  quat: "rotation",
  euler: "Euler",
  vel: "velocity",
  ang: "angular",
  lin: "linear",
  num: "number of",
  idx: "index",
  cfg: "settings",
  fov: "field of view",
  res: "resolution",
  lookat: "look at",
  dt: "time step",
  kp: "Kp",
  kv: "Kv",
  id: "ID",
  imu: "IMU",
  dof: "DOF",
  dofs: "DOFs",
  frictionloss: "friction loss",
  obs: "observations",
  len: "length",
};

// Units at the end of an argument's name, which a label shows in brackets
const UNITS: Record<string, string> = { sec: "s", s: "s", m: "m", rad: "rad", deg: "°", hz: "Hz" };

/** Text with its first letter in upper case. */
export const capitalize = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** A noun with "a" or "an" before it. */
export function withArticle(noun: string): string {
  const startsWithVowel = /^[aeiou]/.test(noun);
  return `${startsWithVowel ? "an" : "a"} ${noun}`;
}

/**
 * An argument's name as a label, like "Max episode length (s)" for max_episode_length_sec. The
 * forms show the name itself on hover, since the code, the docs and the spec use it.
 */
export function humanize(name: string): string {
  const words = name
    .split("_")
    .filter(Boolean)
    .map((word) => word.toLowerCase());
  // A name that is only a unit, like "s", is the argument's name and not its unit
  const unit = words.length > 1 ? UNITS[words[words.length - 1]] : undefined;
  if (unit) words.pop();

  const spelledOut = words.map((word, index) => {
    // At the end, "num" is the count of what comes before it, like decimate_face_num
    const isCount = word === "num" && index > 0 && index === words.length - 1;
    return isCount ? "count" : (WORDS[word] ?? word);
  });
  const label = capitalize(spelledOut.join(" "));
  return unit ? `${label} (${unit})` : label;
}

/** A count with its noun, like "1 change" or "3 changes". */
export const countText = (count: number, noun: string) => `${count} ${noun}${count > 1 ? "s" : ""}`;
