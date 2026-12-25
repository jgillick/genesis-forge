import type { TryResult } from "../shared/api";

// How many digits a tried function's value is shown with
const VALUE_DIGITS = 4;
// How many decimals the robot's position is shown with: a millimetre
const POSITION_DECIMALS = 3;

/** What happened when a function was tried: an error, where the robot ended up, or the value it gave. */
export function TryOutcome({ result, category }: { result: TryResult; category: string }) {
  if (!result.ok) return <FailedTry result={result} />;
  if (result.robot) {
    const [x, y, z] = result.robot.pos.map((coordinate) => coordinate.toFixed(POSITION_DECIMALS));
    return (
      <div className="try-outcome ok">
        <p>
          It ran. The robot's base is now at ({x}, {y}, {z}).
        </p>
        <Printed text={result.printed} />
      </div>
    );
  }
  if (result.changed) {
    return (
      <div className="try-outcome ok">
        <p>It ran.</p>
        {Object.entries(result.changed).map(([name, value]) => (
          <p key={name} className="mono small">
            {name}: {formatValue(value)}
          </p>
        ))}
        <Printed text={result.printed} />
      </div>
    );
  }
  return <ReturnedValue result={result} category={category} />;
}

function FailedTry({ result }: { result: TryResult }) {
  const message = result.error?.message;
  const environmentFailed = result.stage === "build";
  // An error with a line is shown above already, with a button that goes to the line
  const showMessage = !environmentFailed && !result.error?.line;
  return (
    <div className="try-outcome bad">
      {environmentFailed && (
        <p>
          The environment couldn't be built, so the function wasn't run: <span className="mono">{message}</span>
        </p>
      )}
      {showMessage && <p className="mono">{message}</p>}
      <Printed text={result.printed} />
    </div>
  );
}

/** The value a function returned, with warnings if training couldn't use it. */
function ReturnedValue({ result, category }: { result: TryResult; category: string }) {
  const shape = result.shape ?? [];
  // Rewards and terminations give one number per environment. Observations give a row of them.
  const isObservation = category === "observation";
  const givesNumber = category === "reward" || category === "termination";
  const expectedDimensions = isObservation ? 2 : 1;
  const wrongShape = (isObservation || givesNumber) && shape.length !== expectedDimensions;
  const lostColumn = isObservation && shape.length === 1;
  return (
    <div className="try-outcome ok">
      <p className="try-value mono">{formatValue(result.value)}</p>
      {result.non_finite && <p className="warn small">It gave NaN or infinity, which would break training.</p>}
      {category === "termination" && typeof result.value === "boolean" && (
        <p className="small">{result.value ? "The episode would end here." : "The episode would keep going."}</p>
      )}
      <p className="muted small">
        {result.dtype}, shape {formatShape(shape)} with one environment
      </p>
      {wrongShape && (
        <p className="warn small">
          A {category} should have shape {isObservation ? "(num_envs, N)" : "(num_envs,)"}.
          {lostColumn && " Index with [:, i:i+1] rather than [:, i] to keep the column."}
        </p>
      )}
      <Printed text={result.printed} />
    </div>
  );
}

function Printed({ text }: { text?: string }) {
  if (!text) return null;
  return (
    <>
      <p className="muted small">It printed:</p>
      <pre className="printed">{text}</pre>
    </>
  );
}

/** A shape the way Python writes a tuple, like "(1, 3)" or "(1,)". */
function formatShape(shape: number[]): string {
  const sizes = shape.join(", ");
  return shape.length === 1 ? `(${sizes},)` : `(${sizes})`;
}

function formatValue(value: unknown): string {
  const formatOne = (single: unknown) =>
    typeof single === "number" ? Number(single.toPrecision(VALUE_DIGITS)).toString() : String(single);
  return Array.isArray(value) ? `[${value.map(formatOne).join(", ")}]` : formatOne(value);
}
