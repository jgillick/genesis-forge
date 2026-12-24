// Picking the workspace: the folder that holds the studio's specs, code and runs
import { FormEvent, useEffect, useState } from "react";
import { api, errorMessage, FolderListing, WorkspaceInfo } from "../shared/api";
import { Dialog } from "../shared/Dialog";
import { NO_AUTOFILL } from "../forms/inputs";
import { useLatestRequest } from "../shared/useLatestRequest";

// How the server's error ends when a path isn't a folder, from open_workspace in studio.py
const NOT_A_FOLDER = "isn't a folder";

const folderName = (path: string) => path.split("/").pop();

interface WorkspacePickerProps {
  info: WorkspaceInfo;
  onOpened: (info: WorkspaceInfo) => void;
  /** Keep the open workspace. Leave this out when there's no workspace to go back to. */
  onCancel?: () => void;
}

/**
 * Picks a workspace. There are three ways: the system's folder dialog, a workspace opened before,
 * or a folder typed or browsed to on the page. The first time, the picker fills the page. After
 * that, it opens in a dialog to switch workspaces.
 */
export function WorkspacePicker({ info, onOpened, onCancel }: WorkspacePickerProps) {
  const [listing, setListing] = useState<FolderListing | null>(null);
  const [typed, setTyped] = useState("");
  const [error, setError] = useState<string | null>(null);
  // Whether the typed folder doesn't exist. The error then has a button to make it.
  const [missing, setMissing] = useState(false);
  const [opening, setOpening] = useState(false);
  // Whether the system's folder dialog is open
  const [choosing, setChoosing] = useState(false);
  // Whether to show the field and folder list on the page. The first time, they only show if the
  // system's dialog couldn't open.
  const [browsing, setBrowsing] = useState(Boolean(onCancel));

  const startRequest = useLatestRequest();
  const browse = async (path?: string) => {
    const isLatest = startRequest();
    try {
      const next = await api.folders(path);
      const isStale = !isLatest();
      if (isStale) return;
      setListing(next);
      setTyped(next.path);
      setError(null);
      setMissing(false);
    } catch (error) {
      const stillWanted = isLatest();
      if (stillWanted) setError(errorMessage(error));
    }
  };
  useEffect(() => {
    browse();
    // Only when the picker first shows. After that, it opens the folders you click.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const typedPath = typed.trim();

  const open = async (path: string, { create = false } = {}) => {
    setOpening(true);
    try {
      const opened = await api.openWorkspace(path, create);
      onOpened(opened);
    } catch (error) {
      const message = errorMessage(error);
      setMissing(message.endsWith(NOT_A_FOLDER));
      setError(message);
    } finally {
      setOpening(false);
    }
  };

  const chooseWithDialog = async () => {
    setChoosing(true);
    setError(null);
    try {
      const { path } = await api.chooseFolder();
      if (path) await open(path);
    } catch (error) {
      // A machine with no display can't open the dialog, so offer the folders on the page
      setError(errorMessage(error));
      setBrowsing(true);
    } finally {
      setChoosing(false);
    }
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (typedPath) open(typedPath);
  };

  const parent = listing?.parent;

  const picker = (
    <>
      <header>
        <h2>{onCancel ? "Switch workspace" : "Pick a workspace"}</h2>
        <p className="muted small">
          The folder where your training environments live. The studio opens it again next time.
        </p>
      </header>

      <button
        className="button primary workspace-choose"
        onClick={chooseWithDialog}
        disabled={choosing || opening}
        autoFocus
      >
        {choosing ? "Waiting for the folder dialog…" : "Choose a folder…"}
      </button>

      {info.recent.length > 0 && (
        <section>
          <div className="nav-heading">Opened before</div>
          {info.recent.map((path) => (
            <button key={path} className="nav-item workspace-recent" disabled={opening} onClick={() => open(path)}>
              <span className="nav-name">{folderName(path)}</span>
              <span className="nav-path">{path}</span>
            </button>
          ))}
        </section>
      )}

      {browsing && (
        <form className="workspace-browse" onSubmit={submit}>
          <div className="nav-heading">Or type or browse to one</div>
          <div className="workspace-path">
            <input
              className="input mono"
              value={typed}
              onChange={(event) => {
                setTyped(event.target.value);
                setMissing(false);
              }}
              aria-label="Folder"
              {...NO_AUTOFILL}
            />
            <button className="button secondary" type="submit" disabled={opening || !typedPath}>
              Open
            </button>
          </div>
          {listing && (
            <ul className="folder-list">
              {parent && (
                <li>
                  <button type="button" onClick={() => browse(parent)}>
                    ‹ Up
                  </button>
                </li>
              )}
              {listing.folders.map((name) => (
                <li key={name}>
                  <button type="button" onClick={() => browse(`${listing.path}/${name}`)}>
                    {name}
                  </button>
                </li>
              ))}
              {!listing.folders.length && <li className="muted small">No folders in it.</li>}
            </ul>
          )}
        </form>
      )}

      {error && (
        <p className="bad small">
          {error}
          {missing && (
            <>
              {" "}
              <button className="link" onClick={() => open(typedPath, { create: true })}>
                Make it and open it
              </button>
            </>
          )}
        </p>
      )}
      {onCancel && (
        <div className="row-actions">
          <button className="button secondary" onClick={onCancel}>
            Cancel
          </button>
        </div>
      )}
    </>
  );

  if (!onCancel) {
    return (
      <div className="workspace-page">
        <div className="modal workspace-picker">{picker}</div>
      </div>
    );
  }
  return (
    <Dialog label="Switch workspace" className="workspace-picker" onClose={onCancel}>
      {picker}
    </Dialog>
  );
}
