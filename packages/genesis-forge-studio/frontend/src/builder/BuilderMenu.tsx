import type { RefObject } from "react";
import { useMenu } from "../app/useMenu";
import type { BuildCheck } from "./useBuildCheck";

interface BuilderMenuProps {
  buildCheck: BuildCheck;
  /** The menu's button, which the export panel gives the focus back to */
  button: RefObject<HTMLButtonElement>;
  onRename: () => void;
  onDuplicate: () => void;
  onShowJson: () => void;
  onExport: () => void;
  onDelete: () => void;
}

/** What you can do with the whole spec, besides editing and training it. */
export function BuilderMenu({
  buildCheck,
  button,
  onRename,
  onDuplicate,
  onShowJson,
  onExport,
  onDelete,
}: BuilderMenuProps) {
  const { open, setOpen, container } = useMenu(button);
  const choose = (action: () => void) => () => {
    setOpen(false);
    // A dialog gives the focus back to what had it, and the menu's items are about to go
    button.current?.focus();
    action();
  };
  return (
    <div className="builder-menu" ref={container}>
      <button
        ref={button}
        className="button ghost"
        aria-haspopup="menu"
        aria-expanded={open}
        disabled={buildCheck.running}
        onClick={() => setOpen(!open)}
      >
        {buildCheck.running ? "Building…" : "More"}
        {!buildCheck.running && <span className="menu-caret" aria-hidden />}
      </button>
      {open && (
        <div className="popover builder-menu-items" role="menu">
          <button role="menuitem" onClick={choose(onRename)}>
            Rename
            <span className="muted small">Change this experiment's name.</span>
          </button>
          <button role="menuitem" onClick={choose(onDuplicate)}>
            Duplicate
            <span className="muted small">Make a copy of this experiment to change.</span>
          </button>
          <button role="menuitem" onClick={choose(buildCheck.run)}>
            Check build
            <span className="muted small">Build the environment in Genesis to catch errors before training.</span>
          </button>
          <button role="menuitem" onClick={choose(onShowJson)}>
            Show the JSON
            <span className="muted small">View the experiment's file (read only).</span>
          </button>
          <button role="menuitem" onClick={choose(onExport)}>
            Export to code
            <span className="muted small">Create a Python project from this experiment.</span>
          </button>
          <button role="menuitem" onClick={choose(onDelete)}>
            Delete
            <span className="muted small">Move this experiment to the trash.</span>
          </button>
        </div>
      )}
    </div>
  );
}
