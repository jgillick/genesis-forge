// The builder's outline: the scene, and the spec's managers grouped by what they're for
import { Picker } from "../forms/Picker";
import type { ObjectShape } from "../shared/api";
import { useBuilder } from "./BuilderContext";
import { ManagerItems } from "./ManagerItems";
import { managerChoices } from "./outlineChoices";
import { OutlineHeading } from "./OutlineHeading";
import { managersFor, missingTypesFor, PURPOSES, WORLD } from "./purposes";
import { ScenePartItem } from "./ScenePartItem";
import { WorldItems } from "./WorldItems";

interface OutlineProps {
  /** Add a manager of this class */
  onAddManager: (className: string) => void;
  /** Add a group of objects of this shape, like obstacles */
  onAddObjects: (shape: ObjectShape) => void;
}

export function Outline({ onAddManager, onAddObjects }: OutlineProps) {
  const { spec, registry } = useBuilder();
  // The other groups only show when there's something in them
  const managerGroups = PURPOSES.filter((purpose) => {
    if (purpose === WORLD) return false;
    const managers = managersFor(purpose, spec, registry);
    const missingTypes = missingTypesFor(purpose, spec, registry);
    return managers.length + missingTypes.length > 0;
  });
  const importCount = spec.imports?.length ?? 0;
  const importsDetail = importCount ? `${importCount} module${importCount > 1 ? "s" : ""}` : undefined;

  return (
    <nav className="outline" aria-label="Spec">
      <div className="outline-group">
        <OutlineHeading title={WORLD.title} icon={WORLD.icon} />
        <WorldItems onAddObjects={onAddObjects} onAddManager={onAddManager} />
      </div>
      {managerGroups.map((purpose) => (
        <div key={purpose.title} className="outline-group">
          <OutlineHeading title={purpose.title} icon={purpose.icon} />
          <ManagerItems purpose={purpose} onAddManager={onAddManager} />
        </div>
      ))}
      <div className="outline-group outline-adds">
        <Picker
          className="add-manager"
          choices={managerChoices(registry)}
          placeholder="+ Add a manager…"
          searchHint="Find a manager, by name or by what it does"
          onPick={onAddManager}
          floating
        />
      </div>
      <div className="outline-group">
        <OutlineHeading title="Training" icon={"▶\uFE0E"} />
        <ScenePartItem part="training" label="Training" />
        <ScenePartItem part="imports" label="Your code" detail={importsDetail} />
      </div>
    </nav>
  );
}
