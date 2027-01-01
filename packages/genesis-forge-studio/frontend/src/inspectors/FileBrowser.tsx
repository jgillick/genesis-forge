import { FormEvent, useEffect, useState } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { NO_AUTOFILL } from "../forms/autofill";
import { api, errorMessage } from "../shared/api";
import type { Folder } from "../shared/api";
import { CrossIcon } from "../shared/CrossIcon";
import { Dialog } from "../shared/Dialog";
import { useLatestRequest } from "../shared/useLatestRequest";

/** A robot's model file, as the spec writes it */
export interface RobotFile {
  file: string;
  morph: string;
  /** Bolted to the world, like an arm on a table */
  fixed?: boolean;
}

/** Browses the folders on this computer for a URDF or MJCF file. Starts at the spec's folder. */
export function FileBrowser({ onPick, onClose }: { onPick: (file: RobotFile) => void; onClose: () => void }) {
  const { experimentId } = useBuilder();
  const [folder, setFolder] = useState<Folder | null>(null);
  const [typedPath, setTypedPath] = useState("");
  const [error, setError] = useState<string | null>(null);

  const startRequest = useLatestRequest();

  /** Shows a folder. Without a path, the server picks the spec's folder. */
  const open = async (path?: string) => {
    const isLatest = startRequest();
    try {
      const opened = await api.folder(experimentId, path);
      const isStale = !isLatest();
      if (isStale) return;
      setFolder(opened);
      setTypedPath(opened.path);
      setError(null);
    } catch (caught) {
      const stillWanted = isLatest();
      if (stillWanted) setError(errorMessage(caught));
    }
  };

  useEffect(() => {
    open();
    // Only when the browser first shows. After that, it opens the folders you click.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    open(typedPath);
  };

  const parent = folder?.parent;
  const isEmpty = folder !== null && !folder.folders.length && !folder.robots.length;
  // Without its trailing slash, which only the root folder has
  const folderPath = folder?.path.replace(/\/$/, "");

  return (
    <Dialog label="Choose a robot file" className="file-browser" onClose={onClose} closeOnBackdrop>
      <header className="modal-head">
        <h3>Choose a robot file</h3>
        <button className="icon-button" aria-label="Close" onClick={onClose}>
          <CrossIcon />
        </button>
      </header>
      <form className="file-path" onSubmit={onSubmit}>
        <button
          type="button"
          className="button secondary"
          disabled={!parent}
          onClick={() => {
            if (parent) open(parent);
          }}
        >
          ↑ Up
        </button>
        <input
          className="input mono"
          value={typedPath}
          onChange={(event) => setTypedPath(event.target.value)}
          aria-label="Folder"
          {...NO_AUTOFILL}
        />
        <button type="button" className="button secondary" onClick={() => open(folder?.home)}>
          Home
        </button>
      </form>
      {error && <p className="bad small">{error}</p>}
      <ul className="file-list">
        {folder?.folders.map((name) => (
          <li key={name}>
            <button onClick={() => open(`${folderPath}/${name}`)}>
              <span aria-hidden>📁</span> {name}
            </button>
          </li>
        ))}
        {folder?.robots.map((robot) => (
          <li key={robot.name}>
            <button className="robot-file" onClick={() => onPick(robot)}>
              <span className="kind">{robot.morph}</span> {robot.name}
            </button>
          </li>
        ))}
        {isEmpty && <li className="muted small">Nothing here.</li>}
      </ul>
      <p className="muted small">
        Only URDF and MJCF files show. The robot's meshes are found next to its file, so it's used where it is rather
        than copied.
      </p>
    </Dialog>
  );
}
