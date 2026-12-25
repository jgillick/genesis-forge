import type { SpecFile } from "./useSpecFile";

/** Says when the spec's file is gone, or when something else changed it while you had edits. */
export function FileNotice({ file }: { file: SpecFile }) {
  const { conflict, missing, takeFileVersion, keepMine } = file;
  if (missing) {
    return (
      <div className="popover check-banner disk-change" role="alert">
        <div>
          <strong>The spec's file is gone.</strong> It was moved or deleted, or isn't a spec anymore. To keep your
          edits, put the file back and save, or copy them from {"{ }"} JSON.
        </div>
      </div>
    );
  }
  if (!conflict) return null;
  return (
    <div className="popover check-banner disk-change" role="alert">
      <div>
        <strong>The spec's file changed</strong> while you had edits that aren't saved, maybe by an AI assistant.
      </div>
      <div className="disk-change-actions">
        <button
          className="button secondary"
          onClick={() => takeFileVersion(conflict)}
          title="Undo takes you back to your edits"
        >
          Load it
        </button>
        <button
          className="button ghost"
          onClick={() => keepMine(conflict)}
          title="Saving replaces the file with your edits"
        >
          Keep mine
        </button>
      </div>
    </div>
  );
}
