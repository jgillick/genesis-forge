// The inspector: the settings of what's selected, like a manager, an item, a sensor or a link
import { useBuilder } from "../builder/BuilderContext";
import { JointInspector } from "../pages/JointInspector";
import { hasJointPage } from "./hasJointPage";
import { ItemInspector } from "./ItemInspector";
import { LinkInspector } from "./LinkInspector";
import { ManagerInspector } from "./ManagerInspector";
import { ObjectInspector } from "./ObjectInspector";
import { SceneInspector } from "./SceneInspector";
import { SensorInspector } from "./SensorInspector";
import { SiteInspector } from "./SiteInspector";

interface InspectorProps {
  /**
   * A param that the page in the middle already edits, like a command manager's range. The
   * manager's settings leave this param out, so there's one place to change it.
   */
  drawn?: string;
}

export function Inspector({ drawn }: InspectorProps) {
  const { selection, spec, registry } = useBuilder();
  if (!selection) {
    return <p className="muted inspector-empty">Pick something on the left, or a link or site of the robot.</p>;
  }
  switch (selection.kind) {
    case "manager": {
      const { id, item } = selection;
      if (!item) return <ManagerInspector id={id} drawn={drawn} />;
      const manager = spec.managers.find((candidate) => candidate.id === id);
      const isJointPage = manager !== undefined && hasJointPage(manager, registry);
      if (isJointPage) return <JointInspector manager={manager} joint={item} />;
      return <ItemInspector id={id} itemName={item} />;
    }
    case "sensor":
      return <SensorInspector name={selection.name} />;
    case "object":
      return <ObjectInspector name={selection.name} />;
    case "link":
      return <LinkInspector name={selection.name} />;
    case "site":
      return <SiteInspector name={selection.name} />;
    case "scene":
      return <SceneInspector part={selection.part} />;
  }
}
