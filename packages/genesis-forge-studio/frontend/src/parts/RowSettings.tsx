import { useBuilder } from "../builder/BuilderContext";
import type { Selection } from "../builder/selection";
import { ItemInspector } from "../inspectors/ItemInspector";
import { ManagerInspector } from "../inspectors/ManagerInspector";
import { ObjectInspector } from "../inspectors/ObjectInspector";
import { SceneInspector } from "../inspectors/SceneInspector";
import { SensorInspector } from "../inspectors/SensorInspector";

/** The settings inside an open row. */
export function RowSettings({ selection }: { selection: NonNullable<Selection> }) {
  const { spec } = useBuilder();
  switch (selection.kind) {
    case "manager": {
      const manager = spec.managers.find(({ id }) => id === selection.id);
      if (!manager) return null;
      return selection.item ? (
        <ItemInspector id={selection.id} itemName={selection.item} />
      ) : (
        <ManagerInspector manager={manager} />
      );
    }
    case "sensor":
      return <SensorInspector name={selection.name} />;
    case "object":
      return <ObjectInspector name={selection.name} />;
    case "scene":
      return <SceneInspector part={selection.part} />;
    default:
      return null;
  }
}
