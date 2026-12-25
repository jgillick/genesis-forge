import { useState } from "react";
import type { Example, Experiment } from "../shared/api";
import { ExperimentList } from "./ExperimentList";
import { NewSpecForm } from "./NewSpecForm";
import { useMenu } from "./useMenu";

interface ExperimentPickerProps {
  workspace: string;
  experiments: Experiment[];
  examples: Example[];
  selected?: Experiment;
  /** Whether the experiments are still loading */
  searching: boolean;
  onSelect: (id: string) => void;
  onCreated: (experiment: Experiment) => void;
  onSwitchWorkspace: () => void;
  onQuit: () => void;
}

/** The open experiment's name, and a menu to open another, make a new spec, switch workspace or quit. */
export function ExperimentPicker({
  workspace,
  experiments,
  examples,
  selected,
  searching,
  onSelect,
  onCreated,
  onSwitchWorkspace,
  onQuit,
}: ExperimentPickerProps) {
  const { open, setOpen, container, button } = useMenu();
  const [creating, setCreating] = useState(false);
  const specs = experiments.filter(({ kind }) => kind === "spec");
  const codeExperiments = experiments.filter(({ kind }) => kind === "code");
  const emptyLabel = searching ? "Looking for experiments…" : "Pick an experiment";

  const toggle = () => {
    // The menu always opens on the list, not on a form left open last time
    setCreating(false);
    setOpen(!open);
  };
  const pick = (id: string) => {
    setOpen(false);
    onSelect(id);
  };

  return (
    <div className="picker" ref={container}>
      <button ref={button} className="picker-button" onClick={toggle} aria-expanded={open} title={selected?.path}>
        {selected && <span className={`kind kind-${selected.kind}`}>{selected.kind}</span>}
        <span className="picker-name">{selected?.name ?? emptyLabel}</span>
        <span className="picker-caret" aria-hidden>
          ▾
        </span>
      </button>
      {open && (
        <div className="picker-menu">
          <div className="picker-workspace">
            <span className="nav-heading">
              Workspace
              <button
                className="link"
                onClick={() => {
                  setOpen(false);
                  onSwitchWorkspace();
                }}
              >
                Switch…
              </button>
            </span>
            {workspace}
          </div>
          <nav>
            <ExperimentList heading="Spec experiments" experiments={specs} selectedId={selected?.id} onPick={pick} />
            <ExperimentList
              heading="Code experiments"
              experiments={codeExperiments}
              selectedId={selected?.id}
              onPick={pick}
            />
          </nav>
          <div className="picker-foot">
            {creating ? (
              <NewSpecForm
                specs={specs}
                examples={examples}
                onCancel={() => setCreating(false)}
                onCreated={(created) => {
                  setOpen(false);
                  onCreated(created);
                }}
              />
            ) : (
              <button className="button secondary new-spec" onClick={() => setCreating(true)}>
                + New spec
              </button>
            )}
            <button
              className="link quit"
              onClick={() => {
                setOpen(false);
                // This button goes away with the menu, and the dialog gives the focus back when it closes
                button.current?.focus();
                onQuit();
              }}
            >
              Quit Studio
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
