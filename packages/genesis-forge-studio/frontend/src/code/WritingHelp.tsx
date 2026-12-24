import { functionKindOf, HINTS } from "./templates";

interface WritingHelpProps {
  /** The kind of function, a key of FUNCTION_KINDS */
  category: string;
  /** Put code where the cursor is */
  onInsert: (text: string) => void;
}

/** What a function of this kind returns, and code it often needs. */
export function WritingHelp({ category, onInsert }: WritingHelpProps) {
  const kind = functionKindOf(category);
  return (
    <section>
      <h4>Writing a {kind.noun}</h4>
      <p className="small">{kind.returns}</p>
      <p className="muted small">
        <code>env</code> is the whole environment: <code>env.robot</code> is the robot. Each value has one row per
        environment, since thousands train at once.
      </p>
      <ul className="hints">
        {HINTS.map((hint) => (
          <li key={hint.label}>
            <button onClick={() => onInsert(hint.label)} title="Put it where the cursor is">
              <code>{hint.label}</code>
              <span className="muted small">{hint.detail}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
