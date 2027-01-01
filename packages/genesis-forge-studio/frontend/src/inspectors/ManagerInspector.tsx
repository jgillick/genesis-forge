import { useBuilder } from "../builder/BuilderContext";
import { commandRangeSchema, openManagerOf } from "../builder/openManager";
import { DocText } from "../forms/DocText";
import { AddItem } from "../parts/AddItem";
import { CommandView } from "../pages/CommandView";
import { itemGroupsOf, itemsIn, itemWord } from "../pages/items";
import { JointValues } from "../pages/JointValues";
import { Timeline } from "../pages/Timeline";
import type { ManagerData } from "../shared/api";
import { managerType } from "../shared/managers";
import { withArticle } from "../shared/words";
import { hasJointPage } from "./hasJointPage";
import { ManagerSettings } from "./ManagerSettings";

// The types whose list has a button to add to it, in its heading
const HAS_ADD_BUTTON = ["observation", "reward", "termination", "curriculum"];

/** What a manager is, a view of what it holds, and its settings. */
export function ManagerInspector({ manager }: { manager: ManagerData }) {
  const { spec, registry, selection, select, close } = useBuilder();
  const { id } = manager;
  const info = registry?.managers[manager.class];
  const type = managerType(registry, manager);
  // The selection can be one of the manager's joints
  const open = openManagerOf(spec, registry, selection) ?? {
    index: spec.managers.indexOf(manager),
    manager,
    info,
    item: null,
  };
  const groups = itemGroupsOf(manager, registry);
  const selectItem = (item: string | null) => select(item ? { kind: "manager", id, item } : { kind: "manager", id });

  const hasRanges = commandRangeSchema(open) !== undefined;
  const isPerJoint = hasJointPage(manager, registry);
  // Only the lists with a heading of their own, and the first event manager's, have buttons outside its settings
  const hasSameType = spec.managers.some((other) => other !== manager && managerType(registry, other) === type);
  const hasOwnAdds = type === "event" ? hasSameType : !HAS_ADD_BUTTON.includes(type);

  return (
    <div className="inspector-body">
      <span className="mono muted small">{manager.class}</span>
      {info?.doc && <DocText text={info.doc} />}
      {hasOwnAdds && groups.length > 0 && (
        <div className="row-adds">
          {groups.map(({ param, item }) => (
            <AddItem
              key={param}
              manager={manager}
              param={param}
              label={`Add ${withArticle(itemWord(item))}${groups.length > 1 ? ` (${param})` : ""}`}
            />
          ))}
        </div>
      )}
      {hasRanges && <CommandView open={open} />}
      {type === "event" &&
        groups.map(({ param }) => <Timeline key={param} items={itemsIn(manager, param)} onSelect={selectItem} />)}
      <ManagerSettings
        id={id}
        hidden={hasRanges ? ["range"] : []}
        onRenamed={(to) => select({ kind: "manager", id: to })}
        onRemoved={close}
      >
        {isPerJoint && <JointValues open={open} onSelect={selectItem} />}
      </ManagerSettings>
    </div>
  );
}
