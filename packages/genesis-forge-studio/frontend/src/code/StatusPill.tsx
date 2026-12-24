import type { CodeModule } from "./useCodeModule";

/** Whether the module is saved, and whether it has an error. */
export function StatusPill({ code }: { code: CodeModule }) {
  const unsaved = code.dirty || code.isNew;

  let color = "ok";
  if (unsaved) color = "warn";
  if (code.problem) color = "bad";

  let text = "Saved";
  if (unsaved) text = "Unsaved";
  if (code.problem) text = "Has an error";
  if (code.saving) text = "Saving…";

  return <span className={`pill ${color}`}>{text}</span>;
}
