import { useState } from "react";
import type { Run } from "../shared/api";
import { DeployDialog } from "./DeployDialog";

interface DeployButtonProps {
  run: Run;
  onOpen: () => void;
}

/** Opens the dialog that exports a run's policy for a robot. */
export function DeployButton({ run, onOpen }: DeployButtonProps) {
  const [open, setOpen] = useState(false);
  const openDialog = () => {
    onOpen();
    setOpen(true);
  };
  return (
    <>
      <button className="button secondary" onClick={openDialog}>
        Deploy
      </button>
      {open && <DeployDialog run={run} onClose={() => setOpen(false)} />}
    </>
  );
}
