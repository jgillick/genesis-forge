import { useContext } from "react";
import { CrossIcon } from "../shared/CrossIcon";
import { AddKey } from "./AddKey";
import { FnItemList } from "./FnItemList";
import { RenameInput } from "./RenameInput";
import { ValueField } from "./ValueField";
import type { PartFieldProps } from "./fieldProps";
import { FieldLabelContext, FormContext } from "./formContext";
import { itemEdits } from "./itemEdits";
import type { Schema } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { defaultFor } from "../shared/schemas";

/** A dict whose keys you choose, like values by name. */
export function MapField({ item, value, onChange, path }: PartFieldProps & { item: Schema }) {
  const { registry, targets } = useContext(FormContext);
  const items = isPlainObject(value) ? value : {};

  // Items with settings of their own get a card each. Plain values get a row.
  const hasCards = item.type === "object" && Boolean(item.properties);
  const fnCategory = hasCards ? item.properties?.fn?.["x-fn"] : undefined;
  if (fnCategory) {
    return <FnItemList category={fnCategory} item={item} value={value} onChange={onChange} path={path} />;
  }

  const { rename, setItem, remove } = itemEdits(items, onChange);
  const add = (key: string) => onChange({ ...items, [key]: defaultFor(item, registry, targets) });

  return (
    <div className={hasCards ? "map cards" : "map"}>
      {Object.entries(items).map(([key, itemValue]) => {
        const nameInput = (
          <RenameInput label={hasCards ? "Name" : "Key"} value={key} onRename={(to) => rename(key, to)} />
        );
        const removeButton = (
          <button
            className="icon-button"
            title={`Remove ${key}`}
            aria-label={`Remove ${key}`}
            onClick={() => remove(key)}
          >
            <CrossIcon />
          </button>
        );
        const valueField = (
          <FieldLabelContext.Provider value={key}>
            <ValueField
              schema={item}
              value={itemValue}
              onChange={(newValue) => setItem(key, newValue)}
              path={`${path}.${key}`}
            />
          </FieldLabelContext.Provider>
        );
        if (hasCards) {
          return (
            <div key={key} className="map-card">
              <div className="map-card-head">
                {nameInput}
                {removeButton}
              </div>
              {valueField}
            </div>
          );
        }
        return (
          <div key={key} className="map-row">
            {nameInput}
            <div className="param-control">{valueField}</div>
            {removeButton}
          </div>
        );
      })}
      <AddKey hint={hasCards ? "new name" : "new key"} taken={Object.keys(items)} onAdd={add} />
    </div>
  );
}
