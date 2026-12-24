import { Inspector } from "../inspectors/Inspector";

interface InspectorPaneProps {
  /** Whether the settings have the most room. There's no close button then. */
  isWide: boolean;
  /** A param that the page in the middle already edits, so the inspector leaves it out */
  drawn?: string;
  onClose: () => void;
}

/** The settings of what's selected. */
export function InspectorPane({ isWide, drawn, onClose }: InspectorPaneProps) {
  return (
    <aside className={`inspector${isWide ? " wide" : ""}`}>
      {!isWide && (
        <button
          className="icon-button inspector-close"
          aria-label="Close the inspector"
          title="Close (Esc)"
          onClick={onClose}
        >
          ×
        </button>
      )}
      <Inspector drawn={drawn} />
    </aside>
  );
}
