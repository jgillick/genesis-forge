// The title at the top of a manager's page. Clicking it opens the manager's own settings.
import type { ReactNode } from "react";
import type { ManagerData } from "../shared/api";
import { useBuilder } from "./BuilderContext";
import { PageSwitcher } from "./PageSwitcher";
import { managerTitle } from "./purposes";

// This character after a symbol draws it as text rather than as an emoji
const TEXT_STYLE = "\uFE0E";

interface PageTitleProps {
  manager: ManagerData;
  /** The item count, in small text after the title, like "12 joints" */
  count?: ReactNode;
  /** Whether to show the title as selected, because the inspector shows the manager's own settings */
  selected: boolean;
  onSettings: () => void;
}

export function PageTitle({ manager, count, selected, onSettings }: PageTitleProps) {
  const { spec, registry } = useBuilder();
  const { title } = managerTitle(spec, registry, manager);
  // With more than one manager of a kind, the title is already the id
  const showId = title !== manager.id;
  const settingsTip = `${manager.class}'s own settings`;
  return (
    <div className="item-page-lead">
      {/* styles.css shows this in the title's place when the outline is collapsed */}
      <PageSwitcher />
      <button
        className={`item-page-title${selected ? " selected" : ""}`}
        onClick={onSettings}
        aria-pressed={selected}
        title={settingsTip}
      >
        <span className="item-page-name">{title}</span>
        <span className="muted">
          {count && <span>{count}</span>}
          {showId && (
            <span>
              {count && " · "}
              <span className="mono">{manager.id}</span>
            </span>
          )}
        </span>
      </button>
      {/* styles.css shows this button on a narrow screen, where the inspector is closed at first */}
      <button
        className="icon-button settings-button"
        onClick={onSettings}
        aria-label="Its own settings"
        title={settingsTip}
      >
        ⚙{TEXT_STYLE}
      </button>
    </div>
  );
}
