import { useContext } from "react";
import { useBuilder } from "../builder/BuilderContext";
import type { OpenManager } from "../builder/layout";
import { FormContext } from "../forms/formContext";
import { filterKeys } from "../shared/json";
import { confirmRemoval } from "./confirmRemoval";
import { itemsIn, newItem } from "./items";
import type { ItemGroup } from "./items";

/** Functions that add an item to one of the open manager's groups, and remove one. */
export function useItemEdits(
  { index, manager, item: selected }: OpenManager,
  { param, item }: ItemGroup,
  onSelect: (name: string | null) => void,
) {
  const { spec, registry, edit } = useBuilder();
  const { targets } = useContext(FormContext);
  const items = itemsIn(manager, param);
  const setItems = (newItems: Record<string, unknown>) =>
    edit((draft) => {
      draft.managers[index].args[param] = newItems;
    });

  /** Add an item that holds this function, and open it. `extra` has other keys it starts with. */
  const add = (fn: string, extra: Record<string, unknown>) => {
    const [name, added] = newItem(Object.keys(items), item, fn, extra, registry, targets);
    setItems({ ...items, [name]: added });
    onSelect(name);
  };
  const remove = (name: string) => {
    const agreed = confirmRemoval(spec.managers, registry, { managerId: manager.id, param, name });
    if (!agreed) return;
    setItems(filterKeys(items, (other) => other !== name));
    if (selected === name) onSelect(null);
  };
  return { add, remove };
}
