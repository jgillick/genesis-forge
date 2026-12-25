import { useContext } from "react";
import type { OpenManager } from "../builder/layout";
import { FUNCTION_KINDS } from "../code/templates";
import { FnPicker } from "../forms/FnPicker";
import { FormContext, WRITE_YOUR_OWN } from "../forms/formContext";
import { itemCategory, rowGroups } from "./itemRows";
import { itemsIn } from "./items";
import type { ItemGroup } from "./items";
import { useItemEdits } from "./useItemEdits";

interface ItemAddersProps {
  open: OpenManager;
  group: ItemGroup;
  onSelect: (name: string | null) => void;
}

/** A menu of functions for each group of rows, which adds an item to it. */
export function ItemAdders({ open, group, onSelect }: ItemAddersProps) {
  const { code } = useContext(FormContext);
  const { add } = useItemEdits(open, group, onSelect);
  const category = itemCategory(group.item);

  const pick = (choice: string, extra: Record<string, unknown>) => {
    if (choice !== WRITE_YOUR_OWN) {
      add(choice, extra);
      return;
    }
    const kind = FUNCTION_KINDS[category];
    if (kind) code?.open({ module: kind.module, category, create: true, onUse: (fn) => add(fn, extra) });
  };

  return (
    <div className="item-adds">
      {rowGroups(group.item, itemsIn(open.manager, group.param)).map(({ adds, extra }) => (
        <FnPicker
          key={adds}
          className="add-item"
          category={category}
          placeholder={`+ Add ${adds}…`}
          onPick={(choice) => pick(choice, extra)}
        />
      ))}
    </div>
  );
}
