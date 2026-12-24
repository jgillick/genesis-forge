// How the Trained with panel words a run's spec, code and command
import type { TrainedWith } from "../shared/api";
import type { SpecChange } from "./specChanges";

const SHORT_COMMIT_LENGTH = 7;

export type Repository = TrainedWith["git"][number];

/** A count with its noun, like "1 change" or "3 changes". */
export const countText = (count: number, noun: string) => `${count} ${noun}${count > 1 ? "s" : ""}`;

export const branchName = (repository: Repository) => repository.branch ?? "detached";

/** The first characters of the commit a repository was at, or null without one. */
export const shortCommit = (repository: Repository) => repository.commit?.slice(0, SHORT_COMMIT_LENGTH) ?? null;

/** An argument as a shell reads it, in quotes if it has characters a shell treats specially. */
export function quoteForShell(arg: string): string {
  const isPlain = /^[\w./:=@+-]+$/.test(arg);
  if (isPlain) return arg;
  // A quote can't go inside single quotes, so close them, add an escaped quote, and open them again
  const escaped = arg.replace(/'/g, "'\\''");
  return `'${escaped}'`;
}

/** The commit a repository was at, like "main @ 1a2b3c4 + 2 uncommitted", or null without one. */
function commitSummary(repository: Repository | undefined): string | null {
  if (!repository?.commit) return null;
  const commit = `${branchName(repository)} @ ${shortCommit(repository)}`;
  const uncommitted = repository.changed.length;
  return uncommitted ? `${commit} + ${uncommitted} uncommitted` : commit;
}

/** What the closed panel says: the seed, the commit and whether the spec has changed since. */
export function summaryText(data: TrainedWith, changes: SpecChange[] | null): string {
  const parts: string[] = [];
  if (data.seed != null) parts.push(`seed ${data.seed}`);
  const commit = commitSummary(data.git[0]);
  if (commit) parts.push(commit);
  if (changes) {
    parts.push(changes.length ? `${countText(changes.length, "spec change")} since` : "the spec as it is now");
  }
  return parts.join(" · ");
}

/** How the spec the run trained compares with the saved one. `changes` is null if it can't be compared. */
export function specComparison(changes: SpecChange[] | null): string {
  if (changes === null) return "Copied into the run";
  if (!changes.length) return "The same as the spec as it's saved now";
  return `${countText(changes.length, "change")} since, in the spec as it's saved now:`;
}
