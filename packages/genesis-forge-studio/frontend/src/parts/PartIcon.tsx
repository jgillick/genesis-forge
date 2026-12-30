import type { PartId } from "./parts";

const PATHS: Record<PartId, string> = {
  // A robot's head
  robot:
    "M12 7V3.5M10.5 3.5h3M7 7h10a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2zM2 11.5v3M22 11.5v3M9 11v1.5M15 11v1.5M9.5 15.5h5",
  // An arm's joint, with the link it turns
  actuators:
    "M9 10a4 4 0 1 0 0 8 4 4 0 1 0 0-8zM4 21.5h10M9 18v3.5M11.8 11.2l4.5-4.5M18 3a2 2 0 1 0 0 4 2 2 0 1 0 0-4z",
  // Waves from a sensor
  sensors:
    "M12 12h.01M8.5 15.5a5 5 0 0 1 0-7M15.5 8.5a5 5 0 0 1 0 7M5.6 18.4a9 9 0 0 1 0-12.8M18.4 5.6a9 9 0 0 1 0 12.8",
  // A stop sign
  terminations: "M8.3 3h7.4L21 8.3v7.4L15.7 21H8.3L3 15.7V8.3zM9 9l6 6M15 9l-6 6",
  // Lightning
  events: "M13 2.5L4.5 13.5H11l-1 8 8.5-11H12z",
  // Steps going up
  curriculum: "M3 20h4.5v-4.5H12V11h4.5V6.5H21",
  // An eye
  observations: "M2 12c3-5 6.5-7 10-7s7 2 10 7c-3 5-6.5 7-10 7s-7-2-10-7zM12 9a3 3 0 1 0 0 6 3 3 0 1 0 0-6z",
  // Arrows in four directions
  commands: "M12 3v18M3 12h18M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3",
  // Hills
  scene: "M2 19l6-10 4 6 3-4 7 8z",
  // A star
  rewards: "M12 3l2.7 5.7 6.3.8-4.6 4.3 1.2 6.2-5.6-3.1-5.6 3.1 1.2-6.2L3 9.5l6.3-.8z",
  // Two inputs of a network going to an output
  training:
    "M5 4a2 2 0 1 0 0 4 2 2 0 1 0 0-4zM5 16a2 2 0 1 0 0 4 2 2 0 1 0 0-4zM19 10a2 2 0 1 0 0 4 2 2 0 1 0 0-4zM7 7l10 4M7 17l10-4",
};

/** The picture for a part in the rail. */
export function PartIcon({ part }: { part: PartId }) {
  return (
    <svg
      width="22"
      height="22"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
    >
      <path d={PATHS[part]} />
    </svg>
  );
}
