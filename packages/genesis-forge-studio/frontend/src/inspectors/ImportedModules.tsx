import { useContext, useState } from "react";
import type { FormEvent } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { NO_AUTOFILL } from "../forms/autofill";
import { FormContext } from "../forms/formContext";
import { CrossIcon } from "../shared/CrossIcon";

/** The modules a spec imports from outside its folder, and a field that adds one by name. */
export function ImportedModules() {
  const { spec, edit } = useBuilder();
  const { code } = useContext(FormContext);
  const [typed, setTyped] = useState("");
  const imports = spec.imports ?? [];
  const own = code?.modules ?? [];
  const elsewhere = imports.filter((module) => !own.includes(module));

  const setImports = (next: string[]) =>
    edit((draft) => {
      draft.imports = next;
    });
  const addTyped = (event: FormEvent) => {
    event.preventDefault();
    const module = typed.trim();
    const isNew = module !== "" && !imports.includes(module);
    if (isNew) setImports([...imports, module]);
    setTyped("");
  };

  return (
    <>
      <p className="muted small">
        For code outside this experiment's folder. Install its package in the Python environment the studio runs in, for
        example with <span className="mono">pip install -e path/to/your/package</span>, then add it here by its import
        name, like <span className="mono">my_robots.rewards</span>. Any custom managers in it then show up in Add a
        manager.
      </p>
      {elsewhere.length > 0 && (
        <ul className="code-modules">
          {elsewhere.map((module) => (
            <li key={module} className="code-module-head">
              <span className="mono">{module}</span>
              <button
                className="icon-button"
                aria-label={`Stop importing ${module}`}
                title="Stop importing it"
                onClick={() => setImports(imports.filter((imported) => imported !== module))}
              >
                <CrossIcon />
              </button>
            </li>
          ))}
        </ul>
      )}
      <form className="code-import" onSubmit={addTyped}>
        <input
          className="input mono"
          value={typed}
          onChange={(event) => setTyped(event.target.value)}
          placeholder="my_package.rewards"
          aria-label="Module to import"
          {...NO_AUTOFILL}
        />
        <button className="button secondary" type="submit" disabled={!typed.trim()}>
          Import
        </button>
      </form>
    </>
  );
}
