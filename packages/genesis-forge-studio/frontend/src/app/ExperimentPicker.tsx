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
}

/** The open experiment's name, and a menu to open another, make a new one or switch workspace. */
export function ExperimentPicker({
  workspace,
  experiments,
  examples,
  selected,
  searching,
  onSelect,
  onCreated,
  onSwitchWorkspace,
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
        {selected?.kind === "code" && <span className="kind">code</span>}
        <span className="picker-name">{selected?.name ?? emptyLabel}</span>
        <span className="menu-caret" aria-hidden />
      </button>
      {open && (
        <div className="picker-menu">
          <div className="picker-workspace">
            <span className="nav-heading">Workspace</span>
            <span className="picker-folder" title={workspace}>
              {workspace.split(/[/\\]/).pop()}
            </span>
            <button
              className="link"
              onClick={() => {
                setOpen(false);
                onSwitchWorkspace();
              }}
            >
              Switch…
            </button>
          </div>
          {/* The form takes the list's place, so a long one doesn't leave it at the bottom of the window */}
          {!creating && (
            <nav>
              <ExperimentList
                heading="Built in the studio"
                experiments={specs}
                selectedId={selected?.id}
                onPick={pick}
              />
              <ExperimentList
                heading="From your code"
                experiments={codeExperiments}
                selectedId={selected?.id}
                onPick={pick}
              />
            </nav>
          )}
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
                + New experiment
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
