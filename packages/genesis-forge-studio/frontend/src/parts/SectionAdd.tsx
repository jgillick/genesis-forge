import { useBuilder } from "../builder/BuilderContext";
import { newManager } from "../builder/newParts";
import { Picker } from "../forms/Picker";
import type { ManagerData, ObjectShape } from "../shared/api";
import { uniqueName } from "../shared/names";
import { managerChoices, sensorChoices, shapeChoices } from "./addChoices";
import { AddItem } from "./AddItem";
import { managerSection } from "./specRows";
import type { SectionId } from "./parts";

// What the group of observations that only training uses is called, as the examples do
const TRAINING_GROUP = "privileged";

/** What the button of a section that holds managers says. */
const ADD_MANAGER_LABELS: Partial<Record<SectionId, string>> = {
  contacts: "Add a contact manager",
  commands: "Add a command manager",
  actuators: "Add an actuator manager",
  actions: "Add an action manager",
  monitors: "Add a monitor",
  code: "Add a manager",
};

// Starts the docstring of a reward that needs a negative weight, like "Penalize" or "Penalty for"
const PENALTY = /^\s*penal/i;

interface SectionAddProps {
  section: SectionId;
  /** The manager to add to, for a section with a list for each manager. Otherwise it's the first one. */
  managerId?: string;
  /** Says what's missing, in place of the button's own text, when training needs this section */
  todo?: string;
}

/** The buttons that add to a section. Some sections have nothing to add. */
export function SectionAdd({ section, managerId, todo }: SectionAddProps) {
  const { spec, registry, preview, addManager, addSensor, addObjects } = useBuilder();
  const className = todo ? "needed-part" : "add-item";

  /** The manager to add to, or a new one that isn't in the spec yet. */
  const managerFor = (managerClass: string, inSection = section): ManagerData => {
    const existing = spec.managers.find((manager) =>
      managerId ? manager.id === managerId : managerSection(manager, spec, registry) === inSection,
    );
    return existing ?? newManager(managerClass, spec, registry);
  };

  switch (section) {
    case "observations":
      return (
        <AddItem
          manager={managerFor("ObservationManager")}
          label={todo ?? "Add an observation"}
          className={className}
        />
      );
    case "privileged": {
      const manager = managerFor("ObservationManager");
      const isNew = !spec.managers.includes(manager);
      const taken = spec.managers.map(({ id }) => id);
      const named = { ...manager, id: uniqueName("privileged_observations", taken), args: { name: TRAINING_GROUP } };
      return <AddItem manager={isNew ? named : manager} label="Add privileged" />;
    }
    case "sensors":
      return (
        <Picker
          className="add-item"
          choices={sensorChoices(registry)}
          placeholder="Add a sensor"
          searchHint="Find a sensor, by name or by what it measures"
          // It goes on the robot's base. You can move it afterwards.
          onPick={(name) => addSensor({ link: preview?.links[0]?.name ?? null }, name)}
        />
      );
    case "curriculum":
      return <AddItem manager={managerFor("CurriculumManager")} label="Add a curriculum" />;
    case "terrain":
      return (
        <Picker
          className="add-item"
          choices={shapeChoices(registry)}
          placeholder="Add an object"
          searchHint="Find a shape"
          onPick={(shape) => addObjects(shape as ObjectShape)}
        />
      );
    case "on_startup":
    case "on_reset":
    case "on_interval":
      return <AddItem manager={managerFor("EventManager", "on_reset")} param={section} label="Add an event" />;
    case "terminations":
      return (
        <AddItem
          manager={managerFor("TerminationManager")}
          label="Add a termination"
          // Running out of time isn't the robot's fault, so it isn't a failure
          extra={(fn) => (fn === "terminations.timeout" ? { time_out: true } : {})}
        />
      );
    case "rewards":
      return (
        <AddItem
          manager={managerFor("RewardManager")}
          label={todo ?? "Add a reward"}
          className={className}
          // A penalty with a positive weight would reward what it's meant to discourage
          extra={(fn) => (PENALTY.test(registry?.functions[fn]?.doc ?? "") ? { weight: -1 } : {})}
        />
      );
    default: {
      const label = ADD_MANAGER_LABELS[section];
      const choices = managerChoices(section, registry);
      // A manager's own settings have the buttons for its list
      if (managerId || !label || !choices.length) return null;
      return (
        <Picker
          className={className}
          choices={choices}
          placeholder={todo ?? label}
          searchHint="Find one, by name or by what it does"
          onPick={addManager}
        />
      );
    }
  }
}
