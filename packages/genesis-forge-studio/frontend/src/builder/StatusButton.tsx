import { useContext } from "react";
import { FormContext } from "../forms/formContext";
import type { Popover } from "./usePopover";
import type { SpecFile } from "./useSpecFile";

interface StatusButtonProps {
  file: SpecFile;
  problemList: Popover;
}

/** Says whether the spec is saved and how many problems it has. Click it to list the problems. */
export function StatusButton({ file, problemList }: StatusButtonProps) {
  const { problems } = useContext(FormContext);
  const count = problems.length;

  let saveText = "Saved";
  if (file.dirty) saveText = "Unsaved";
  if (file.saving) saveText = "Saving…";

  return (
    <button
      ref={problemList.button}
      className={`status-button${count ? " has-problems" : ""}`}
      onClick={() => count && problemList.toggle()}
      aria-expanded={problemList.isOpen && count > 0}
      title={count ? "Show the problems" : undefined}
    >
      <span className={`dot ${file.dirty ? "status-queued" : "status-completed"}`} aria-hidden />
      {saveText}
      <span className="muted">·</span>
      {count ? `${count} problem${count > 1 ? "s" : ""}` : "no problems"}
    </button>
  );
}
