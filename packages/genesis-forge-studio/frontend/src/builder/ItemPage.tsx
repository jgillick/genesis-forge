import { ItemGroupSection } from "../pages/ItemGroupSection";
import { itemGroupsOf } from "../pages/items";
import { useBuilder } from "./BuilderContext";
import type { ManagerPageProps } from "./ManagerPage";

type ItemPageProps = Pick<ManagerPageProps, "open" | "buildCheck" | "onSelectItem">;

/** A page for a manager that holds items, like rewards. An event manager has a table for each group of them. */
export function ItemPage({ open, buildCheck, onSelectItem }: ItemPageProps) {
  const { registry } = useBuilder();
  return (
    <main className="item-host">
      {itemGroupsOf(open.manager, registry).map((group) => (
        <ItemGroupSection key={group.param} open={open} group={group} buildCheck={buildCheck} onSelect={onSelectItem} />
      ))}
    </main>
  );
}
