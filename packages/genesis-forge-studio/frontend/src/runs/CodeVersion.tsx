import { countText } from "../shared/words";
import { branchName, shortCommit } from "./trainedWithText";
import type { Repository } from "./trainedWithText";

/** The branch and commit a repository was at when a run trained, and whether it had uncommitted changes. */
export function CodeVersion({ repository }: { repository: Repository }) {
  return (
    <>
      <span className="mono">{branchName(repository)}</span> at{" "}
      <span className="mono" title={repository.commit ?? undefined}>
        {shortCommit(repository) ?? "no commit"}
      </span>
      {repository.changed.length > 0 ? (
        <span className="warn" title={repository.changed.join("\n")}>
          {" "}
          with {countText(repository.changed.length, "uncommitted change")}, so the commit alone won't reproduce it
        </span>
      ) : (
        <span className="muted">, nothing uncommitted</span>
      )}
    </>
  );
}
