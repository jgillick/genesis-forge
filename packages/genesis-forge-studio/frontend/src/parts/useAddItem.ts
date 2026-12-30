import { useContext } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { FUNCTION_KINDS } from "../code/templates";
import { FormContext, WRITE_YOUR_OWN } from "../forms/formContext";
import { itemCategory, itemsIn, newItem } from "../pages/items";
import type { ItemGroup } from "../pages/items";
import type { ManagerData, SpecData } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { policyGroups } from "./specRows";

/** Lets training use a new group of observations, next to the ones the policy sees. */
function addToTraining(draft: SpecData, group: string) {
  const cfg = isPlainObject(draft.training?.cfg) ? draft.training.cfg : {};
  const groups = isPlainObject(cfg.obs_groups) ? cfg.obs_groups : {};
  const actor = policyGroups(draft);
  const critic = Array.isArray(groups.critic) ? groups.critic : actor;
  draft.training = { ...draft.training, cfg: { ...cfg, obs_groups: { ...groups, actor, critic: [...critic, group] } } };
}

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
    const items = itemsIn(manager, param);
    const [name, added] = newItem(Object.keys(items), item, fn, extra(fn), registry, targets);
    edit((draft) => {
      let draftManager = draft.managers.find(({ id }) => id === manager.id);
      if (!draftManager) {
        draftManager = structuredClone(manager);
        draft.managers.push(draftManager);
        const group = manager.args.name;
        const isObservations = registry?.managers[manager.class]?.type === "observation";
        const isForTraining = isObservations && typeof group === "string" && !policyGroups(draft).includes(group);
        if (isForTraining) addToTraining(draft, group);
      }
      draftManager.args[param] = { ...items, [name]: added };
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
