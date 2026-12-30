import { useBuilder } from "../builder/BuilderContext";
import { ItemEditor } from "../forms/ItemEditor";
import { confirmRemoval } from "../pages/confirmRemoval";
import { getItemNames, itemGroupOf, itemWord } from "../pages/items";
import { isPlainObject } from "../shared/json";
import { managerPath } from "../shared/managers";
import { itemNameProblem } from "../shared/names";
import { renameItem } from "../shared/refs";

interface ItemInspectorProps {
  /** The manager's id */
  id: string;
  itemName: string;
}

/** One item of a manager, like a reward, with a button to remove it. */
export function ItemInspector({ id, itemName }: ItemInspectorProps) {
  const { spec, registry, edit, select, close } = useBuilder();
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
  const place = { managerId: id, param: group.param, name: itemName };
  const setItems = (next: Record<string, unknown>) =>
    edit((draft) => {
      draft.managers[index].args[group.param] = next;
    });
  const rename = (to: string) => {
    const problem = itemNameProblem(to, getItemNames(manager, registry));
    if (problem) return problem;
    edit((draft) => {
      draft.managers = renameItem(draft.managers, registry, place, to);
    });
    select({ kind: "manager", id, item: to });
    return null;
  };
  const remove = () => {
    const agreed = confirmRemoval(spec.managers, registry, place);
    if (!agreed) return;
    const { [itemName]: _, ...otherItems } = items;
    setItems(otherItems);
    close();
  };

  return (
    <div className="inspector-body">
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
