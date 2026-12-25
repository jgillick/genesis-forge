import { useBuilder } from "../builder/BuilderContext";
import { managerTitle } from "../builder/purposes";
import { ItemEditor } from "../forms/ItemEditor";
import { itemWord } from "../pages/itemRows";
import { itemGroupOf } from "../pages/items";
import { isPlainObject, renameKey } from "../shared/json";
import { managerPath, managerType } from "../shared/managers";
import { renameRefs, renameRewardNames } from "../shared/refs";

interface ItemInspectorProps {
  /** The manager's id */
  id: string;
  itemName: string;
}

/** One item of a manager, like a reward, picked in the table beside the inspector. */
export function ItemInspector({ id, itemName }: ItemInspectorProps) {
  const { spec, registry, edit, select } = useBuilder();
  const index = spec.managers.findIndex((candidate) => candidate.id === id);
  const manager = spec.managers[index];
  const group = itemGroupOf(manager, registry, itemName);
  const groupValue = group ? manager?.args[group.param] : undefined;
  const items = isPlainObject(groupValue) ? groupValue : null;
  if (!manager || !group || !items || !(itemName in items)) {
    return (
      <p className="muted inspector-empty">
        There's no '{itemName}' in {id} any more.
      </p>
    );
  }
  const path = `${managerPath(index, manager.id)}.${group.param}.${itemName}`;
  const setItems = (next: Record<string, unknown>) =>
    edit((draft) => {
      draft.managers[index].args[group.param] = next;
    });
  const rename = (to: string) => {
    if (!to || to === itemName || to in items) return `'${to}' is already taken.`;
    const refPrefix = `${id}.${group.param}.`;
    const isReward = managerType(registry, manager) === "reward";
    edit((draft) => {
      draft.managers[index].args[group.param] = renameKey(items, itemName, to);
      draft.managers = renameRefs(draft.managers, `${refPrefix}${itemName}`, `${refPrefix}${to}`);
      if (isReward) draft.managers = renameRewardNames(draft.managers, registry, itemName, to);
    });
    select({ kind: "manager", id, item: to });
    return null;
  };
  const remove = () => {
    const { [itemName]: _, ...otherItems } = items;
    setItems(otherItems);
    select({ kind: "manager", id });
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <button className="link-button crumb" onClick={() => select({ kind: "manager", id })}>
          {managerTitle(spec, registry, manager).title} ›
        </button>
        <h2>{itemName}</h2>
      </header>
      <ItemEditor
        name={itemName}
        item={group.item}
        value={items[itemName]}
        path={path}
        onChange={(next) => setItems({ ...items, [itemName]: next })}
        onRename={rename}
        withWeight
      />
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove this {itemWord(group.item)}
        </button>
      </div>
    </div>
  );
}
