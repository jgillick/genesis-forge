// A manager page's title, shared by its tables and pictures: what it is, which opens its own
// settings, and a switcher to the other managers where the outline has folded to a rail
import type { ReactNode } from "react";

interface PageTitleProps {
  title: string;
  /** The item count, in small text after the title, like "12 joints" */
  count?: ReactNode;
  managerId: string;
  managerClass: string;
  /** Whether its own settings are what the inspector shows */
  selected: boolean;
  onSettings: () => void;
  /** Takes the title's place where the outline is a rail, to move between managers without it */
  switcher?: ReactNode;
}

export function PageTitle({ title, count, managerId, managerClass, selected, onSettings, switcher }: PageTitleProps) {
  // The id, unless it's the title already, as it is when there's more than one of its kind
  const detail = [count, title !== managerId && <span className="mono">{managerId}</span>].filter(Boolean);
  return (
    <div className="item-page-lead">
      {switcher}
      <button
        className={`item-page-title${selected ? " selected" : ""}`}
        onClick={onSettings}
        title={`${managerClass}'s own settings`}
      >
        <span className="item-page-name">{title}</span>
        <span className="muted">
          {detail.map((part, i) => (
            <span key={i}>
              {i > 0 && " · "}
              {part}
            </span>
          ))}
        </span>
      </button>
      {/* On a narrow screen the inspector only opens when asked, so show a settings button */}
      <button
        className="icon-button settings-button"
        onClick={onSettings}
        aria-label="Its own settings"
        title={`${managerClass}'s own settings`}
      >
        ⚙{"\uFE0E"}
      </button>
    </div>
  );
}
