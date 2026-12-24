import { useBuilder } from "../builder/BuilderContext";
import type { OpenManager } from "../builder/layout";
import { managerTitle } from "../builder/purposes";
import { useHasProblemUnder } from "../builder/useHasProblemUnder";
import { managerPath } from "../shared/managers";
import { humanize } from "../shared/words";
import { ItemRow } from "./ItemRow";
import { itemColumns, rowGroups } from "./itemRows";
import { itemsIn } from "./items";
import type { ItemGroup } from "./items";
import type { ItemSizes } from "./itemSizes";
import { rowArrowKeys } from "./rowArrowKeys";
import { useItemEdits } from "./useItemEdits";

// The Name, What it does and Remove columns, which every table has
const FIXED_COLUMNS = 3;

interface ItemTableProps {
  open: OpenManager;
  group: ItemGroup;
  /** For observations: the items' sizes, which get a column */
  sizes: ItemSizes | null;
  onSelect: (name: string | null) => void;
}

/** A table of a manager's items, like its rewards. The inspector beside it edits the selected item. */
export function ItemTable({ open, group, sizes, onSelect }: ItemTableProps) {
  const { spec, registry } = useBuilder();
  const hasProblemUnder = useHasProblemUnder();
  const { remove } = useItemEdits(open, group, onSelect);
  const { index, manager, item: selected } = open;
  const items = itemsIn(manager, group.param);
  const columns = itemColumns(group.item, items);
  const extraColumns = [sizes !== null, columns.timing, columns.weight].filter(Boolean);
  const columnCount = FIXED_COLUMNS + columns.settings.length + extraColumns.length;
  const groups = rowGroups(group.item, items);
  const namesInRowOrder = groups.flatMap(({ names }) => names);
  const path = `${managerPath(index, manager.id)}.${group.param}`;

  return (
    <table
      className="item-table"
      role="grid"
      tabIndex={0}
      aria-label={managerTitle(spec, registry, manager).title}
      onKeyDown={rowArrowKeys(namesInRowOrder, selected, onSelect)}
    >
      <thead>
        <tr>
          <th>Name</th>
          <th className="item-about">What it does</th>
          {sizes && <th className="item-size">Size</th>}
          {columns.timing && <th>When</th>}
          {columns.settings.map((setting) => (
            <th key={setting}>{humanize(setting)}</th>
          ))}
          {columns.weight && <th className="item-weight">Weight</th>}
          <th aria-label="Remove" />
        </tr>
      </thead>
      {groups.map(({ title, adds, names }) => (
        <tbody key={adds}>
          {title && (
            <tr className="item-group">
              <td colSpan={columnCount}>
                {title} <span className="faint">{names.length}</span>
              </td>
            </tr>
          )}
          {names.map((name) => (
            <ItemRow
              key={name}
              name={name}
              value={items[name]}
              columns={columns}
              size={sizes?.[name]}
              hasProblems={hasProblemUnder(`${path}.${name}`)}
              isSelected={name === selected}
              onSelect={() => onSelect(name)}
              onRemove={() => remove(name)}
            />
          ))}
        </tbody>
      ))}
    </table>
  );
}
