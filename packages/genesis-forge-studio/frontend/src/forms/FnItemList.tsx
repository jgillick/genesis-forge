import { useContext, useState } from "react";
import { FUNCTION_KINDS } from "../code/templates";
import { FnPicker } from "./FnPicker";
import { Term } from "./Term";
import type { PartFieldProps } from "./fieldProps";
import { FormContext, WRITE_YOUR_OWN } from "./formContext";
import { itemEdits } from "./itemEdits";
import { itemSections } from "./itemSections";
import { newItem } from "../pages/items";
import type { Schema } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { itemNameProblem } from "../shared/names";

/**
 * A dict of items that each hold a function, like rewards. You add an item by picking its
 * function. The item is named after the function, and you can rename it.
 */
export function FnItemList({
  item,
  category,
  value,
  onChange,
  path,
}: PartFieldProps & { item: Schema; category: string }) {
  const { registry, targets, code } = useContext(FormContext);
  // The name of the item whose settings are shown
  const [openItem, setOpenItem] = useState<string | null>(null);
  const items = isPlainObject(value) ? value : {};
  const { rename, setItem, remove } = itemEdits(items, onChange);
  const sections = itemSections(item, category, items);

  const addFunction = (fnName: string, extra: Record<string, unknown>) => {
    const [key, added] = newItem(Object.keys(items), item, fnName, extra, registry, targets);
    onChange({ ...items, [key]: added });
    // Show the new item's settings, since you usually set them next
    setOpenItem(key);
  };
  const addChoice = (choice: string, extra: Record<string, unknown>) => {
    if (choice !== WRITE_YOUR_OWN) {
      addFunction(choice, extra);
      return;
    }
    const kind = FUNCTION_KINDS[category];
    if (!kind) return;
    code?.open({ module: kind.module, category, create: true, onUse: (fnName) => addFunction(fnName, extra) });
  };
  const renameItem = (from: string, to: string) => {
    const problem = itemNameProblem(to, Object.keys(items)) ?? rename(from, to);
    if (!problem) setOpenItem(to);
    return problem;
  };

  const hasTitles = sections[0].title !== null;
  return (
    <div className={`term-groups${hasTitles ? " sectioned" : ""}`}>
      {sections.map((section) => (
        <section key={section.title ?? "all"} className="term-group">
          {section.title && (
            <header className="term-group-head">
              <h4>
                {section.title}
                <span className="term-count">{section.entries.length}</span>
              </h4>
              {section.doc && <p className="muted small">{section.doc}</p>}
            </header>
          )}
          <div className="terms">
            {section.entries.map(([key, itemValue]) => (
              <Term
                key={key}
                name={key}
                item={item}
                value={itemValue}
                path={`${path}.${key}`}
                open={openItem === key}
                onToggle={() => setOpenItem(openItem === key ? null : key)}
                onChange={(newValue) => setItem(key, newValue)}
                onRename={(to) => renameItem(key, to)}
                onRemove={() => remove(key)}
              />
            ))}
          </div>
          <FnPicker
            className="map-add-fn"
            category={category}
            placeholder={`+ Add ${section.adds}…`}
            onPick={(choice) => addChoice(choice, section.extra)}
          />
        </section>
      ))}
    </div>
  );
}
