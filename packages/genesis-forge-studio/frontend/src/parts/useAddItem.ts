import { useContext } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { FUNCTION_KINDS } from "../code/templates";
import { FormContext, WRITE_YOUR_OWN } from "../forms/formContext";
import { getItemNames, itemCategory, itemsIn, newItem } from "../pages/items";
import type { ItemGroup } from "../pages/items";
import type { ManagerData } from "../shared/api";
import { addTrainingGroup, getObservationGroup } from "./observationGroups";
import { managerSection } from "./specRows";

/**
 * Returns a function that adds an item to a manager, like a reward, and opens it. It adds the manager
 * too, if the spec doesn't have it yet. `extra` returns other keys that an item with this function
 * starts with.
 */
export function useAddItem(
  manager: ManagerData,
  { param, item }: ItemGroup,
  extra: (fn: string) => Record<string, unknown>,
) {
  const { registry, edit, select } = useBuilder();
  const { targets, code } = useContext(FormContext);

  const add = (fn: string) => {
    let name = "";
    edit((draft) => {
      let draftManager = draft.managers.find(({ id }) => id === manager.id);
      if (!draftManager) {
        draftManager = structuredClone(manager);
        draft.managers.push(draftManager);
        const isForTraining = managerSection(manager, draft, registry) === "privileged";
        if (isForTraining) addTrainingGroup(draft, registry, getObservationGroup(manager));
      }
      // The spec can have changed while you wrote a function, so add to what it has now
      const items = itemsIn(draftManager, param);
      const [newName, added] = newItem(getItemNames(draftManager, registry), item, fn, extra(fn), registry, targets);
      draftManager.args[param] = { ...items, [newName]: added };
      name = newName;
    });
    select({ kind: "manager", id: manager.id, item: name });
  };

  return (choice: string) => {
    if (choice !== WRITE_YOUR_OWN) {
      add(choice);
      return;
    }
    const category = itemCategory(item);
    const kind = FUNCTION_KINDS[category];
    if (kind) code?.open({ module: kind.module, category, create: true, onUse: add });
  };
}
