/** The unit a range is measured in, from the range's name. Empty if the name doesn't say. */
export function unitOf(name: string): string {
  const isAngularVelocity = name.startsWith("ang_vel");
  if (isAngularVelocity) return "rad/s";
  const isVelocity = name.includes("vel");
  if (isVelocity) return "m/s";
  const isAngle = ["heading", "pitch", "roll", "yaw"].includes(name);
  if (isAngle) return "rad";
  const isPosition = ["x", "y", "z"].includes(name);
  return isPosition ? "m" : "";
}
