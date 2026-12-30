import { useState } from "react";
import type { FormEvent } from "react";
import { NO_AUTOFILL } from "../forms/autofill";
import { Dialog } from "../shared/Dialog";
import { useBuilder } from "./BuilderContext";

/** Changes the spec's name but not its file's, since the studio finds a spec's runs by its file. */
export function RenameSpec({ onClose }: { onClose: () => void }) {
  const { spec, edit } = useBuilder();
  const [name, setName] = useState(spec.name);
  const newName = name.trim();

  const rename = (event: FormEvent) => {
    event.preventDefault();
    if (newName !== spec.name) {
      edit((draft) => {
        draft.name = newName;
      });
    }
    onClose();
  };

  return (
    <Dialog label="Rename the spec" className="rename-spec" onClose={onClose}>
      <header className="modal-head">
        <h3>Rename the spec</h3>
      </header>
      <form className="new-spec-form" onSubmit={rename}>
        <label>
          Name
          <input
            className="input"
            value={name}
            onChange={(event) => setName(event.target.value)}
            onFocus={(event) => event.target.select()}
            autoFocus
            required
            {...NO_AUTOFILL}
          />
        </label>
        <p className="muted small">Its file keeps the same name, so its past runs stay with it.</p>
        <div className="row-actions">
          <button className="button primary" type="submit" disabled={!newName}>
            Rename
          </button>
          <button className="button secondary" type="button" onClick={onClose}>
            Cancel
          </button>
        </div>
      </form>
    </Dialog>
  );
}
