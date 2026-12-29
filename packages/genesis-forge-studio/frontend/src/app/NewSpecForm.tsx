import { useState } from "react";
import type { FormEvent } from "react";
import { NO_AUTOFILL } from "../forms/autofill";
import { api, errorMessage } from "../shared/api";
import type { Example, Experiment } from "../shared/api";

interface NewSpecFormProps {
  /** The specs found in the workspace, which a new one can copy */
  specs: Experiment[];
  examples: Example[];
  onCreated: (experiment: Experiment) => void;
  /** Shows a Cancel button. Leave it out where there's nothing to go back to. */
  onCancel?: () => void;
}

/** Makes a spec in the workspace: a blank one, or a copy of an example or another spec. */
export function NewSpecForm({ specs, examples, onCreated, onCancel }: NewSpecFormProps) {
  const [name, setName] = useState("");
  // "blank", an example's id or a spec's id, as api.newSpec takes it
  const [startFrom, setStartFrom] = useState("blank");
  const [error, setError] = useState<string | null>(null);
  // A workspace in the Genesis Forge checkout finds the checkout's examples too
  const examplePaths = new Set(examples.map(({ path }) => path));
  const ownSpecs = specs.filter(({ path }) => !examplePaths.has(path));

  const chooseStart = (id: string) => {
    const nameOf = (startId: string) => examples.find((example) => example.id === startId)?.name ?? "";
    // Keep a name you typed, but not one that was filled in from another example
    const isTyped = name.trim() !== "" && name !== nameOf(startFrom);
    if (!isTyped) setName(nameOf(id));
    setStartFrom(id);
  };

  const create = async (event: FormEvent) => {
    event.preventDefault();
    try {
      const created = await api.newSpec(name.trim(), startFrom);
      onCreated(created);
    } catch (error) {
      setError(errorMessage(error));
    }
  };

  return (
    <form className="new-spec-form" onSubmit={create}>
      <label>
        Name
        <input
          className="input"
          value={name}
          onChange={(event) => setName(event.target.value)}
          autoFocus
          required
          placeholder="go2-walk"
          {...NO_AUTOFILL}
        />
      </label>
      <label>
        Start from
        <select className="input" value={startFrom} onChange={(event) => chooseStart(event.target.value)}>
          <option value="blank">Blank template</option>
          {examples.length > 0 && (
            <optgroup label="Examples">
              {examples.map((example) => (
                <option key={example.id} value={example.id}>
                  {example.name}
                </option>
              ))}
            </optgroup>
          )}
          {ownSpecs.length > 0 && (
            <optgroup label="In this workspace">
              {ownSpecs.map((spec) => (
                <option key={spec.id} value={spec.id}>
                  A copy of {spec.name}
                </option>
              ))}
            </optgroup>
          )}
        </select>
      </label>
      {error && <p className="bad small">{error}</p>}
      <div className="row-actions">
        <button className="button primary" type="submit" disabled={!name.trim()}>
          Create
        </button>
        {onCancel && (
          <button className="button secondary" type="button" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>
      <p className="muted small">Saved in the workspace's specs/ folder.</p>
    </form>
  );
}
