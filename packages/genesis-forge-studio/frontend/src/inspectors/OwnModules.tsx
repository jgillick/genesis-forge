import { useContext } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { FUNCTION_KINDS } from "../code/templates";
import { FormContext } from "../forms/formContext";
import { capitalize } from "../shared/words";
import { functionsLabel, kindOf } from "./codeModules";

/** The modules next to the spec, and buttons that start a new function of each kind. */
export function OwnModules() {
  const { spec, registry, edit } = useBuilder();
  const { code } = useContext(FormContext);
  const imports = spec.imports ?? [];
  const own = code?.modules ?? [];
  const importModule = (module: string) =>
    edit((draft) => {
      draft.imports = [...imports, module];
    });

  return (
    <>
      {own.length ? (
        <ul className="code-modules">
          {own.map((module) => {
            const isImported = imports.includes(module);
            return (
              <li key={module}>
                <div className="code-module-head">
                  <span className="mono">{module}.py</span>
                  {!isImported && (
                    <button className="link" onClick={() => importModule(module)}>
                      Import it
                    </button>
                  )}
                  <button
                    className="button ghost"
                    onClick={() => code?.open({ module, category: kindOf(module, registry) })}
                  >
                    Open
                  </button>
                </div>
                <p className="muted small">
                  {isImported
                    ? functionsLabel(module, registry)
                    : "Not in this experiment's imports, so what's in it can't be picked."}
                </p>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="muted small">None yet. Start one with a function of its kind:</p>
      )}
      <div className="code-new">
        {Object.entries(FUNCTION_KINDS).map(([category, kind]) => (
          <button
            key={category}
            className="button secondary"
            title={`Add a ${kind.noun} to ${kind.module}.py`}
            disabled={!code}
            onClick={() => code?.open({ module: kind.module, category, create: true })}
          >
            + {capitalize(kind.noun)}
          </button>
        ))}
      </div>
    </>
  );
}
