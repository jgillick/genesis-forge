import { useBuilder } from "./BuilderContext";
import { managersFor, managerTitle, PURPOSES } from "./purposes";

/** A menu of the managers, in the outline's groups. It takes the place of the page's title. */
export function PageSwitcher() {
  const { spec, registry, selection, select } = useBuilder();
  const groups = PURPOSES.map((purpose) => ({
    title: purpose.title,
    managers: managersFor(purpose, spec, registry),
  })).filter((group) => group.managers.length > 0);
  return (
    <select
      className="page-switcher"
      value={selection?.kind === "manager" ? selection.id : undefined}
      onChange={(event) => select({ kind: "manager", id: event.target.value })}
      aria-label="Go to another manager"
    >
      {groups.map((group) => (
        <optgroup key={group.title} label={group.title}>
          {group.managers.map((manager) => (
            <option key={manager.id} value={manager.id}>
              {managerTitle(spec, registry, manager).title}
            </option>
          ))}
        </optgroup>
      ))}
    </select>
  );
}
