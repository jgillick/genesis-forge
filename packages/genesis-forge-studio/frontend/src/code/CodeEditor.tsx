// Where you write your own MDP functions: a Python editor for a module next to the spec. It saves
// the module, shows the line an error is on, and can run a function on the robot as you've posed it.
import { useEffect } from "react";
import { CrossIcon } from "../shared/CrossIcon";
import { Dialog } from "../shared/Dialog";
import { StatusPill } from "./StatusPill";
import type { CodeRequest } from "./templates";
import { TryPanel } from "./TryPanel";
import { useCodeModule } from "./useCodeModule";
import { useTryFunction } from "./useTryFunction";
import { WritingHelp } from "./WritingHelp";

interface CodeEditorProps {
  request: CodeRequest;
  /** Called after a save, so the builder can import the module and read the catalog again */
  onSaved: (module: string) => void;
  /** Called with whether leaving would lose something you wrote */
  onUnsavedChange: (hasUnsavedWork: boolean) => void;
  onClose: () => void;
}

export default function CodeEditor({ request, onSaved, onUnsavedChange, onClose }: CodeEditorProps) {
  const code = useCodeModule(request, onSaved);
  const functionTry = useTryFunction(request, code);
  const { file, className, hasUnsavedWork } = code;
  useEffect(() => {
    onUnsavedChange(hasUnsavedWork);
    return () => onUnsavedChange(false);
  }, [hasUnsavedWork, onUnsavedChange]);
  const busy = code.saving || functionTry.trying;

  /** Put the picked function in the field that opened the editor. */
  const use = async () => {
    if (code.dirty) {
      const didSave = await code.save();
      if (!didSave) return;
    }
    request.onUse?.(code.fullName);
    onClose();
  };

  const close = () => {
    if (hasUnsavedWork) {
      const closeAnyway = window.confirm(`Your changes to ${file} aren't saved. Close anyway?`);
      if (!closeAnyway) return;
    }
    onClose();
  };

  return (
    <Dialog label={`Editing ${file}`} className="code-editor" onClose={close}>
      <header className="modal-head">
        <div className="code-title">
          <h3 className="mono">{file}</h3>
          <StatusPill code={code} />
        </div>
        <div className="code-actions">
          <button className="button secondary" disabled={busy} onClick={() => code.save()} title="Save (⌘S)">
            Save
          </button>
          <button className="icon-button" aria-label="Close" onClick={close}>
            <CrossIcon />
          </button>
        </div>
      </header>
      <div className="code-body">
        <div className="code-host" ref={code.host} />
        <aside className="code-side">
          <TryPanel code={code} functionTry={functionTry} category={request.category} />
          {request.onUse && (
            <section>
              <button className="button" disabled={!className || busy} onClick={use}>
                Use {className || "it"} here
              </button>
            </section>
          )}
          <WritingHelp category={request.category} onInsert={code.insert} />
        </aside>
      </div>
    </Dialog>
  );
}
