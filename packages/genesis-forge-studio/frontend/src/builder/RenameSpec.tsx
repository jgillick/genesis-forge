import { useBuilder } from "./BuilderContext";
import { NameDialog } from "./NameDialog";

/** Changes the spec's name but not its file's, since the studio finds a spec's runs by its file. */
export function RenameSpec({ onClose }: { onClose: () => void }) {
  const { spec, edit } = useBuilder();
  const rename = (name: string) => {
    if (name !== spec.name) {
      edit((draft) => {
        draft.name = name;
      });
    }
    onClose();
  };
  return (
    <NameDialog
      title="Rename this experiment"
      initialName={spec.name}
      note="The file name stays the same, so past runs stay with the experiment."
      submitLabel="Rename"
      onSubmit={rename}
      onClose={onClose}
    />
  );
}
