import type { CheckResult } from "../shared/api";

/** The result of a build check: the sizes of what was built, or the error. */
export function CheckBanner({ result, onClose }: { result: CheckResult; onClose: () => void }) {
  return (
    <div className={`popover check-banner ${result.ok ? "ok" : "error"}`}>
      <div>
        {result.ok ? (
          <>
            <strong>It builds.</strong> {result.actions} actions
            {Object.entries(result.observations ?? {}).map(([name, size]) => (
              <span key={name}>
                , {size} observations in <span className="mono">{name}</span>
              </span>
            ))}
            .
          </>
        ) : (
          <>
            <strong>It doesn't build.</strong> <span className="mono">{result.error}</span>
            {result.output && (
              <details>
                <summary>Traceback</summary>
                <pre>{result.output}</pre>
              </details>
            )}
          </>
        )}
      </div>
      <button className="link" onClick={onClose}>
        Dismiss
      </button>
    </div>
  );
}
