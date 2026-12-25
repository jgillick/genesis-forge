import { useBuilder } from "../builder/BuilderContext";
import type { OpenManager } from "../builder/layout";
import { observationSizes } from "../builder/observationSizes";
import { PageTitle } from "../builder/PageTitle";
import type { BuildCheck } from "../builder/useBuildCheck";
import { ItemAdders } from "./ItemAdders";
import { isTimed, itemWord } from "./itemRows";
import { groupTitle, itemGroupsOf, itemsIn } from "./items";
import type { ItemGroup } from "./items";
import { historyLength, totalSize } from "./itemSizes";
import type { ItemSizes } from "./itemSizes";
import { ItemTable } from "./ItemTable";
import { SizeBar } from "./SizeBar";
import { Timeline } from "./Timeline";

/** The count beside the page's title: how many items there are, or how many values the policy sees. */
function countText({ manager }: OpenManager, groups: ItemGroup[], sizes: ItemSizes | null): string {
  const total = sizes && totalSize(sizes);
  if (total !== null) return `${total * historyLength(manager)} values`;
  const itemCount = groups.reduce((count, { param }) => count + Object.keys(itemsIn(manager, param)).length, 0);
  return String(itemCount);
}

interface ItemGroupSectionProps {
  open: OpenManager;
  group: ItemGroup;
  buildCheck: BuildCheck;
  /** Open an item, or the manager's own settings for null */
  onSelect: (name: string | null) => void;
}

/**
 * One group of a manager's items, with its table. Most managers have one group, which is their
 * whole page. An event manager has several, and the first has the page's title.
 */
export function ItemGroupSection({ open, group, buildCheck, onSelect }: ItemGroupSectionProps) {
  const { registry } = useBuilder();
  const { manager, info, item: selected } = open;
  const groups = itemGroupsOf(manager, registry);
  const isOnlyGroup = groups.length === 1;
  const isFirstGroup = groups[0].param === group.param;
  const items = itemsIn(manager, group.param);
  const itemCount = Object.keys(items).length;
  const sizes = info?.type === "observation" ? observationSizes(manager, group.param, buildCheck.lastBuild) : null;
  const adders = <ItemAdders open={open} group={group} onSelect={onSelect} />;

  return (
    <div className="item-page">
      {isFirstGroup && (
        <header className="item-page-head">
          <PageTitle
            manager={manager}
            count={countText(open, groups, isOnlyGroup ? sizes : null)}
            selected={!selected}
            onSettings={() => onSelect(null)}
          />
          {isOnlyGroup && adders}
        </header>
      )}
      {!isOnlyGroup && (
        <header className="item-section-head">
          <h3 className="item-section-title">
            {groupTitle(group.param)} <span className="faint">{itemCount}</span>
          </h3>
          {adders}
        </header>
      )}
      {sizes && itemCount > 0 && <SizeBar open={open} sizes={sizes} buildCheck={buildCheck} onSelect={onSelect} />}
      {itemCount > 0 ? (
        <ItemTable open={open} group={group} sizes={sizes} onSelect={onSelect} />
      ) : (
        <p className="muted item-empty">No {itemWord(group.item)}s yet. Add one from the list above.</p>
      )}
      {isTimed(group.item) && itemCount > 0 && <Timeline items={items} selected={selected} onSelect={onSelect} />}
    </div>
  );
}
