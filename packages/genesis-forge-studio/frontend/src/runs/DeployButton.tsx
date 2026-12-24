import { useState } from "react";
import type { Run } from "../shared/api";
import { DeployDialog } from "./DeployDialog";

/** Opens the dialog that exports a run's policy for a robot. */
export function DeployButton({ run }: { run: Run }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button className="button secondary" onClick={() => setOpen(true)}>
        Deploy
      </button>
      {open && <DeployDialog run={run} onClose={() => setOpen(false)} />}
    </>
  );
}
