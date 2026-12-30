import { iterationsText } from "../runs/runText";
import type { Run } from "../shared/api";
import { dayOf, timeOf } from "./runDays";
import { RunDot } from "./RunDot";
import { RunMenuList } from "./RunMenuList";
import { useMenu } from "./useMenu";

interface RunMenuProps {
  /** The experiment's runs, newest first */
  runs: Run[];
  selected: Run;
  onSelect: (id: string) => void;
}

/** The run that's shown, and a menu to pick another. If a different one is training, there's a button to go to it. */
export function RunMenu({ runs, selected, onSelect }: RunMenuProps) {
  const { open, setOpen, container, button } = useMenu();
  const training = runs.find(({ status }) => status === "running");
  const isOtherTraining = training !== undefined && training.id !== selected.id;

  const pick = (id: string) => {
    setOpen(false);
    button.current?.focus();
    onSelect(id);
  };

  return (
    <div className="run-menu">
      <div className="picker" ref={container}>
        <button ref={button} className="button secondary" onClick={() => setOpen(!open)} aria-expanded={open}>
          <RunDot run={selected} />
          {dayOf(selected)}, {timeOf(selected)}
          <span className="muted">{iterationsText(selected)}</span>
          <span className="menu-caret" aria-hidden />
        </button>
        {open && (
          <div className="picker-menu run-menu-list">
            <RunMenuList runs={runs} selectedId={selected.id} onPick={pick} />
          </div>
        )}
      </div>
      {runs.length > 1 && (
        <span className="muted small">
          Run {runs.length - runs.indexOf(selected)} of {runs.length}
        </span>
      )}
      {isOtherTraining && (
        <button className="button ghost small" onClick={() => onSelect(training.id)}>
          <RunDot run={training} />
          Go to the run that's training
        </button>
      )}
    </div>
  );
}
