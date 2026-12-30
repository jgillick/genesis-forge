import { useBuilder } from "../builder/BuilderContext";
import { FnPicker } from "../forms/FnPicker";
import { itemCategory, itemGroupsOf } from "../pages/items";
import type { ItemGroup } from "../pages/items";
import type { ManagerData } from "../shared/api";
import { useAddItem } from "./useAddItem";

interface AddItemProps {
  /** The manager to add to. If the spec doesn't have it yet, adding an item adds it as well. */
  manager: ManagerData;
  /** The manager's argument to add to, for one with several lists. Otherwise it's the only one. */
  param?: string;
  label: string;
  className?: string;
  /** Other keys that an item with this function starts with */
  extra?: (fn: string) => Record<string, unknown>;
}

const NOTHING_EXTRA = () => ({});

/** A button that opens the functions that fit one of a manager's lists, and adds the one you pick. */
export function AddItem({ manager, param, label, className = "add-item", extra = NOTHING_EXTRA }: AddItemProps) {
  const { registry } = useBuilder();
  const groups = itemGroupsOf(manager, registry);
  const group = param ? groups.find((candidate) => candidate.param === param) : groups[0];
  if (!group) return null;
  return <GroupPicker manager={manager} group={group} label={label} className={className} extra={extra} />;
}

function GroupPicker({
  manager,
  group,
  label,
  className,
  extra,
}: Required<Omit<AddItemProps, "param">> & { group: ItemGroup }) {
  const add = useAddItem(manager, group, extra);
  return <FnPicker className={className} category={itemCategory(group.item)} placeholder={label} onPick={add} />;
}
