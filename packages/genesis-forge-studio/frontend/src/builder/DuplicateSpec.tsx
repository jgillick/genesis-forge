import { useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { Experiment } from "../shared/api";
import { copyName } from "../shared/names";
import { useBuilder } from "./BuilderContext";
import { NameDialog } from "./NameDialog";
import type { SpecFile } from "./useSpecFile";

interface DuplicateSpecProps {
  file: Pick<SpecFile, "dirty" | "save">;
  onCreated: (copy: Experiment) => void;
  onClose: () => void;
}

/** Makes a copy of the spec, and opens it. The server copies the file, so edits are saved first. */
export function DuplicateSpec({ file, onCreated, onClose }: DuplicateSpecProps) {
  const { spec, experimentId } = useBuilder();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const duplicate = async (name: string) => {
    setBusy(true);
    setError(null);
    try {
      const isSaved = !file.dirty || (await file.save());
      if (!isSaved) {
        setError("Your changes couldn't be saved, so no copy was made.");
        return;
      }
      const copy = await api.newSpec(name, experimentId);
      onClose();
      onCreated(copy);
    } catch (error) {
      setError(errorMessage(error));
    } finally {
      setBusy(false);
    }
  };

  const note = "The copy starts with no runs of its own.";
  return (
    <NameDialog
      title={`Duplicate ${spec.name}`}
      initialName={copyName(spec.name)}
      note={file.dirty ? `${note} Your unsaved changes are saved to this experiment first.` : note}
      submitLabel={file.dirty ? "Save and duplicate" : "Duplicate"}
      error={error}
      busy={busy}
      onSubmit={duplicate}
      onClose={onClose}
    />
  );
}
