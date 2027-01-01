import { VIEWS } from "./pageHash";
import type { View } from "./pageHash";

interface ViewTabsProps {
  view: View;
  runCount: number;
  onOpen: (view: View) => void;
}

/** The buttons in the top bar that switch a spec between its builder and its runs. */
export function ViewTabs({ view, runCount, onOpen }: ViewTabsProps) {
  const labels: Record<View, string> = { build: "Build", runs: runCount ? `Runs (${runCount})` : "Runs" };
  return (
    <div className="view-tabs" role="group" aria-label="View">
      {VIEWS.map((choice) => (
        <button
          key={choice}
          aria-pressed={view === choice}
          className={`view-tab${view === choice ? " selected" : ""}`}
          onClick={() => onOpen(choice)}
        >
          {labels[choice]}
        </button>
      ))}
    </div>
  );
}
