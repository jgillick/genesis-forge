import { TryOutcome } from "./TryOutcome";
import type { CodeModule } from "./useCodeModule";
import type { FunctionTry } from "./useTryFunction";

interface TryPanelProps {
  code: CodeModule;
  functionTry: FunctionTry;
  /** The kind of function, a key of FUNCTION_KINDS */
  category: string;
}

/** Picks one of the module's functions and runs it, and shows the module's last problem. */
export function TryPanel({ code, functionTry, category }: TryPanelProps) {
  const { classes, className, problem } = code;
  const { trying, result, tryIt } = functionTry;
  const problemLine = problem?.line;
  return (
    <section>
      <h4>Try it</h4>
      <p className="muted small">
        Runs it on the robot as it's posed in the Robot panel, standing still. The first try builds the environment,
        which takes a few seconds.
      </p>
      <div className="try-row">
        <select
          className="input mono"
          value={className}
          onChange={(event) => code.pickClass(event.target.value)}
          aria-label="Function to try"
          disabled={!classes.length}
        >
          {classes.map((name) => (
            <option key={name}>{name}</option>
          ))}
        </select>
        <button className="button" disabled={!className || code.saving || trying} onClick={tryIt}>
          {trying ? "Running…" : "Try it"}
        </button>
      </div>
      {problem && (
        <div className="code-problem">
          <p className="bad">{problem.message}</p>
          {problemLine && (
            <button className="link-button" onClick={() => code.goToLine(problemLine)}>
              Go to line {problemLine}
            </button>
          )}
        </div>
      )}
      {result && <TryOutcome result={result} category={category} />}
    </section>
  );
}
