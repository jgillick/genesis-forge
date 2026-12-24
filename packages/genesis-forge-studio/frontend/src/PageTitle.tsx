// The title at the top of a manager's page. Clicking it opens the manager's own settings.
import type { ReactNode } from "react";

// This character after a symbol draws it as text rather than as an emoji
const TEXT_STYLE = "\uFE0E";

interface PageTitleProps {
  title: string;
  /** The item count, in small text after the title, like "12 joints" */
  count?: ReactNode;
  managerId: string;
  managerClass: string;
  /** Whether the inspector shows the manager's own settings */
  selected: boolean;
  onSettings: () => void;
  /** A menu of the other managers. It takes the title's place when the outline is collapsed. */
  switcher?: ReactNode;
}

export function PageTitle({ title, count, managerId, managerClass, selected, onSettings, switcher }: PageTitleProps) {
  const settingsTip = `${managerClass}'s own settings`;
  // With more than one manager of a kind, the title is already the id
  const showId = title !== managerId;
  return (
    <div className="item-page-lead">
      {switcher}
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
              <span className="mono">{managerId}</span>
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
