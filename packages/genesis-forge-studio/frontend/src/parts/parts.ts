// The parts of a spec, and which part and section each manager is in
export const PART_IDS = [
  "robot",
  "actuators",
  "sensors",
  "observations",
  "commands",
  "rewards",
  "terminations",
  "events",
  "curriculum",
  "scene",
  "training",
] as const;
export type PartId = (typeof PART_IDS)[number];

export interface Part {
  id: PartId;
  name: string;
  /** What to know before changing it */
  about: string;
  /** Whether its settings show on the robot, so it stays in view beside them */
  showsRobot: boolean;
}

/** The parts, in the order you'd set them up. */
export const PARTS: Part[] = [
  { id: "robot", name: "Robot", about: "The robot you're training, and where it starts.", showsRobot: true },
  {
    id: "actuators",
    name: "Actuators",
    about: "The motors that move your robot's joints, and how the policy's actions control them.",
    showsRobot: true,
  },
  {
    id: "sensors",
    name: "Sensors",
    about: "Sensors on the robot, and contacts to track. Observations, rewards and terminations can use them.",
    showsRobot: true,
  },
  {
    id: "observations",
    name: "Observations",
    about: "What the policy sees before it picks its next actions. Only use what your real robot can measure.",
    showsRobot: false,
  },
  {
    id: "commands",
    name: "Commands",
    about:
      "What the robot is told to do, like a velocity to follow. They change during an episode, so it learns to follow any of them.",
    showsRobot: false,
  },
  {
    id: "rewards",
    name: "Rewards",
    about:
      "What the policy learns from. A positive weight encourages a behavior, and a negative one discourages it. If your robot does something odd, look here first.",
    showsRobot: false,
  },
  {
    id: "terminations",
    name: "Terminations",
    about: "What ends an episode, like falling over or running out of time.",
    showsRobot: false,
  },
  {
    id: "events",
    name: "Events",
    about: "Things that happen to the robot and objects, like going back to a starting position, or a push.",
    showsRobot: false,
  },
  {
    id: "curriculum",
    name: "Curriculum",
    about: "Changes the environment as training goes on, usually to make the task harder.",
    showsRobot: false,
  },
  {
    id: "scene",
    name: "Scene",
    about: "The terrain and objects around the robot, the camera, and the simulator.",
    showsRobot: true,
  },
  {
    id: "training",
    name: "Training",
    about: "How the policy, a small neural network, is trained.",
    showsRobot: false,
  },
];

export const partNamed = (id: PartId): Part => PARTS.find((part) => part.id === id)!;

export type SectionId =
  | "robot"
  | "actuators"
  | "actions"
  | "sensors"
  | "contacts"
  | "observations"
  | "privileged"
  | "commands"
  | "rewards"
  | "terminations"
  | "on_startup"
  | "on_reset"
  | "on_interval"
  | "event-managers"
  | "terrain"
  | "simulation"
  | "run"
  | "curriculum"
  | "learning"
  | "monitors"
  | "code";

export interface Section {
  id: SectionId;
  part: PartId;
  /** Left out for a part with one main section, which the part's name already describes */
  title?: string;
  /** What the title means, for a term that the part's own text doesn't explain */
  about?: string;
  /** Whether to leave it out while it's empty */
  isOptional?: boolean;
}

/** The sections of every part's page, in order. */
export const SECTIONS: Section[] = [
  { id: "robot", part: "robot" },
  { id: "actuators", part: "actuators", title: "Actuator managers" },
  { id: "actions", part: "actuators", title: "Action managers" },
  { id: "sensors", part: "sensors", title: "Sensors" },
  { id: "contacts", part: "sensors", title: "Contact managers" },
  { id: "observations", part: "observations", title: "Policy observations" },
  {
    id: "privileged",
    part: "observations",
    title: "Privileged observations",
    about:
      "Extra information that helps score the policy during training. The policy never sees it, so your real robot doesn't need to measure it.",
  },
  { id: "commands", part: "commands" },
  { id: "rewards", part: "rewards" },
  { id: "terminations", part: "terminations" },
  // One manager has the events of every section after it
  { id: "event-managers", part: "events", isOptional: true },
  { id: "on_startup", part: "events", title: "On startup", about: "Once, when the environment is built." },
  { id: "on_reset", part: "events", title: "On reset", about: "At the start of every episode." },
  { id: "on_interval", part: "events", title: "On interval", about: "Every so often during an episode." },
  { id: "curriculum", part: "curriculum" },
  { id: "terrain", part: "scene", title: "Terrain and objects" },
  { id: "simulation", part: "scene", title: "Camera and simulator" },
  { id: "run", part: "training", title: "Training run" },
  { id: "learning", part: "training", title: "Networks and algorithm" },
  {
    id: "monitors",
    part: "training",
    title: "Monitors",
    about: "Log extra values to the run's charts, like the power your motors draw.",
  },
  { id: "code", part: "training", title: "Your own code" },
];

interface ManagerSections {
  /** Where its items go, or the manager itself if it holds none */
  items: SectionId;
  /** Where the manager itself goes, if it's apart from its items */
  manager?: SectionId;
}

// The sections for each type of manager. An event also goes by when it happens, and an
// observation by whether the policy sees it, so theirs is only where they usually go.
const SECTIONS_BY_TYPE: Record<string, ManagerSections> = {
  actuator: { items: "actuators" },
  action: { items: "actions" },
  contact: { items: "contacts" },
  observation: { items: "observations" },
  command: { items: "commands" },
  reward: { items: "rewards" },
  termination: { items: "terminations" },
  event: { items: "on_reset", manager: "event-managers" },
  terrain: { items: "terrain" },
  curriculum: { items: "curriculum" },
  monitor: { items: "monitors" },
};

export const sectionsForType = (type: string): ManagerSections => SECTIONS_BY_TYPE[type] ?? { items: "code" };

export const partOfSection = (id: SectionId): PartId => SECTIONS.find((section) => section.id === id)!.part;
