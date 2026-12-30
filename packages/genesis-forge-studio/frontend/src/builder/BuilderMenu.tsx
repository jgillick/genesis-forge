import type { RefObject } from "react";
import { useMenu } from "../app/useMenu";
import type { BuildCheck } from "./useBuildCheck";

interface BuilderMenuProps {
  buildCheck: BuildCheck;
  /** The menu's button, which the export panel gives the focus back to */
  button: RefObject<HTMLButtonElement>;
  onRename: () => void;
  onShowJson: () => void;
  onExport: () => void;
}

/** What you can do with the whole spec, besides editing and training it. */
export function BuilderMenu({ buildCheck, button, onRename, onShowJson, onExport }: BuilderMenuProps) {
  const { open, setOpen, container } = useMenu(button);
  const choose = (action: () => void) => () => {
    setOpen(false);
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
        {!buildCheck.running && <span aria-hidden> ▾</span>}
      </button>
      {open && (
        <div className="popover builder-menu-items" role="menu">
          <button role="menuitem" onClick={choose(onRename)}>
            Rename
            <span className="muted small">Change the name it has in the studio</span>
          </button>
          <button role="menuitem" onClick={choose(buildCheck.run)}>
            Check build
            <span className="muted small">Build it once, to find what only building it shows</span>
          </button>
          <button role="menuitem" onClick={choose(onShowJson)}>
            Show the JSON
            <span className="muted small">The spec's file, read only</span>
          </button>
          <button role="menuitem" onClick={choose(onExport)}>
            Export to code
            <span className="muted small">Write it as a plain Python project, to go on in code</span>
          </button>
        </div>
      )}
    </div>
  );
}
