import { useState } from "react";
import type { FormEvent } from "react";
import { NO_AUTOFILL } from "../forms/autofill";
import { Dialog } from "../shared/Dialog";

interface NameDialogProps {
  title: string;
  initialName: string;
  /** What to know about the name, or what happens next */
  note: string;
  submitLabel: string;
  /** Why it didn't work, if it didn't */
  error?: string | null;
  busy?: boolean;
  onSubmit: (name: string) => void;
  onClose: () => void;
}

/** Asks for an experiment's name. */
export function NameDialog({ title, initialName, note, submitLabel, error, busy, onSubmit, onClose }: NameDialogProps) {
  const [name, setName] = useState(initialName);
  const newName = name.trim();
  const submit = (event: FormEvent) => {
    event.preventDefault();
    onSubmit(newName);
  };
  return (
    <Dialog label={title} className="name-dialog" onClose={onClose} busy={busy}>
      <header className="modal-head">
        <h3>{title}</h3>
      </header>
      <form className="new-spec-form" onSubmit={submit}>
        <label>
          Name
          <input
            className="input"
            value={name}
            onChange={(event) => setName(event.target.value)}
            onFocus={(event) => event.target.select()}
            required
            {...NO_AUTOFILL}
          />
        </label>
        <p className="muted small">{note}</p>
        {error && (
          <p className="bad small" role="alert">
            {error}
          </p>
        )}
        <div className="row-actions">
          <button className="button primary" type="submit" disabled={!newName || busy}>
            {submitLabel}
          </button>
          <button className="button secondary" type="button" onClick={onClose} disabled={busy}>
            Cancel
          </button>
        </div>
      </form>
    </Dialog>
  );
}
