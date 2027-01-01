import type { Download } from "./useDeploy";

/** Says that the download started, and what to look out for on the robot. */
export function DeployResult({ download }: { download: Download }) {
  return (
    <div className="deploy-result" role="status">
      <p>
        Downloaded{" "}
        <a href={download.url} download>
          {download.file}
        </a>
        .
      </p>
      {download.warnings.length > 0 && (
        <>
          <strong>Before you run it on a robot</strong>
          <ul>
            {download.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}
