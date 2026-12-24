import { Picker } from "../forms/Picker";
import type { ManagerData } from "../shared/api";
import { managerPath } from "../shared/managers";
import { useBuilder } from "./BuilderContext";
import { managerChoices } from "./outlineChoices";
import { OutlineItem } from "./OutlineItem";
import { managersFor, managerTitle, missingTypesFor } from "./purposes";
import type { Purpose } from "./purposes";
import { useHasProblemUnder } from "./useHasProblemUnder";

interface ManagerItemsProps {
  purpose: Purpose;
  /** Add a manager of this class */
  onAddManager: (className: string) => void;
}

/** One group's managers, then a box for each manager that's missing and needed to train. */
export function ManagerItems({ purpose, onAddManager }: ManagerItemsProps) {
  const { spec, registry } = useBuilder();
  return (
    <>
      {managersFor(purpose, spec, registry).map((manager) => (
        <ManagerItem key={manager.id} manager={manager} />
      ))}
      {missingTypesFor(purpose, spec, registry).map((type) => (
        <Picker
          key={type}
          className="add-manager needed-manager"
          choices={managerChoices(registry).filter((choice) => registry?.managers[choice.name]?.type === type)}
          placeholder={purpose.types[type]}
          searchHint={`Find a manager for the ${purpose.types[type].toLowerCase()}`}
          onPick={onAddManager}
          floating
        />
      ))}
    </>
  );
}

function ManagerItem({ manager }: { manager: ManagerData }) {
  const { spec, registry } = useBuilder();
  const hasProblemUnder = useHasProblemUnder();
  const { title, plain } = managerTitle(spec, registry, manager);
  const path = managerPath(spec.managers.indexOf(manager), manager.id);
  return (
    <OutlineItem
      target={{ kind: "manager", id: manager.id }}
      label={title}
      // Show the id under a plain name, so you can find the manager a reference names
      detail={plain ? manager.id : undefined}
      hasProblems={hasProblemUnder(path)}
    />
  );
}
