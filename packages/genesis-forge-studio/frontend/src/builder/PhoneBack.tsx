import { useBuilder } from "./BuilderContext";
import type { OpenManager } from "./layout";
import { managerTitle } from "./purposes";

interface PhoneBackProps {
  /** The manager whose settings or item cover its table, or null when nothing covers one */
  managerOverTable: OpenManager | null;
  onBackToTable: () => void;
  onShowOutline: () => void;
}

/** A phone shows one column at a time. This button goes back to the column before. */
export function PhoneBack({ managerOverTable, onBackToTable, onShowOutline }: PhoneBackProps) {
  const { spec, registry } = useBuilder();
  return (
    <nav className="phone-back">
      {managerOverTable ? (
        <button className="link-button" onClick={onBackToTable}>
          ‹ {managerTitle(spec, registry, managerOverTable.manager).title}
        </button>
      ) : (
        <button className="link-button" onClick={onShowOutline}>
          ‹ {spec.name}
        </button>
      )}
    </nav>
  );
}
