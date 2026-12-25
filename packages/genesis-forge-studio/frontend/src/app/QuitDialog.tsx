// Asks before quitting the studio stops a run
import { Dialog } from "../shared/Dialog";

interface QuitDialogProps {
  onQuit: () => void;
  onCancel: () => void;
}

export function QuitDialog({ onQuit, onCancel }: QuitDialogProps) {
  return (
    <Dialog label="Training is still running" className="quit-dialog" onClose={onCancel}>
      <header className="modal-head">
        <h3>Training is still running</h3>
      </header>
      <p>Quitting the studio stops it. The checkpoints it has saved are kept.</p>
      <div className="row-actions">
        <button className="button primary" onClick={onCancel}>
          Keep training
        </button>
        <button className="button danger" onClick={onQuit}>
          Stop and quit
        </button>
      </div>
    </Dialog>
  );
}
