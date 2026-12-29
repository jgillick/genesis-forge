import { useBuilder } from "../builder/BuilderContext";
import { DocText } from "../forms/DocText";
import { ManagerSettings } from "./ManagerSettings";

interface ManagerInspectorProps {
  id: string;
  /** A param that the page in the middle already edits, if any */
  drawn?: string;
}

/** What a manager is, and its settings. */
export function ManagerInspector({ id, drawn }: ManagerInspectorProps) {
  const { spec, registry, select } = useBuilder();
  const manager = spec.managers.find((candidate) => candidate.id === id);
  if (!manager) return <p className="muted inspector-empty">There's no manager '{id}' any more.</p>;
  const doc = registry?.managers[manager.class]?.doc;
  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">{manager.class}</span>
        <h2>{manager.id}</h2>
        {doc && <DocText text={doc} />}
      </header>
      <ManagerSettings
        id={id}
        hidden={drawn ? [drawn] : []}
        onRenamed={(to) => select({ kind: "manager", id: to })}
        onRemoved={() => select(null)}
      />
    </div>
  );
}
