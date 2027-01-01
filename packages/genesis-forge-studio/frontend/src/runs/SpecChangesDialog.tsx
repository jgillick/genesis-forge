import { CrossIcon } from "../shared/CrossIcon";
import { Dialog } from "../shared/Dialog";
import { groupBy } from "../shared/json";
import { countText } from "../shared/words";
import { SpecChangeRow } from "./SpecChangeRow";
import type { SpecChange } from "./specChanges";

interface SpecChangesDialogProps {
  changes: SpecChange[];
  onClose: () => void;
}

/** Everything that has changed in the spec since a run trained it, grouped by where it is. */
export function SpecChangesDialog({ changes, onClose }: SpecChangesDialogProps) {
  const groups = groupBy(changes, (change) => change.group);
  return (
    <Dialog label="Changes since this run" className="spec-changes" onClose={onClose} closeOnBackdrop>
      <header className="modal-head">
        <h3>{countText(changes.length, "change")} since this run</h3>
        <button className="icon-button" aria-label="Close" onClick={onClose}>
          <CrossIcon />
        </button>
      </header>
      <p className="muted small spec-changes-note">What the run trained with → what the experiment has now.</p>
      {/* It scrolls, so the keyboard needs a way into it */}
      <div className="spec-changes-body" role="region" aria-label="The changes" tabIndex={0}>
        {groups.map(([group, groupChanges]) => (
          <section key={group}>
            <h4>{group}</h4>
            <ul>
              {groupChanges.map((change) => (
                <SpecChangeRow key={change.setting} change={change} />
              ))}
            </ul>
          </section>
        ))}
      </div>
    </Dialog>
  );
}
