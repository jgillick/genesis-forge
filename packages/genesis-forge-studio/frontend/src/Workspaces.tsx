// Picking the workspace: the folder a studio keeps its specs, code and runs in
import { FormEvent, useEffect, useState } from "react";
import { api, errorMessage, FolderListing, WorkspaceInfo } from "./api";
import { Dialog } from "./Dialog";
import { NO_AUTOFILL } from "./inputs";

/**
 * Pick a workspace: with the system's folder dialog, one opened before, or any folder browsed to
 * or typed here, for when there's no dialog. A folder that isn't there yet can be made. Shown on
 * its own the first time, and over the studio to switch.
 */
export function WorkspacePicker({
  info,
  onOpened,
  onCancel,
}: {
  info: WorkspaceInfo;
  onOpened: (info: WorkspaceInfo) => void;
  /** Leave it as it was. Left out the first time, when there's no workspace to go back to. */
  onCancel?: () => void;
}) {
  const [listing, setListing] = useState<FolderListing | null>(null);
  const [typed, setTyped] = useState("");
  const [error, setError] = useState<string | null>(null);
  // The folder typed isn't there, so opening it offers to make it
  const [missing, setMissing] = useState(false);
  const [opening, setOpening] = useState(false);
  // The system's dialog is open, and the studio waits for it
  const [choosing, setChoosing] = useState(false);
  // Typing or browsing to a folder in the page: in the switcher, or the first time only when
  // the system's dialog couldn't open, as there's no other way then
  const [browsing, setBrowsing] = useState(Boolean(onCancel));

  const browse = async (path?: string) => {
    try {
      const next = await api.folders(path);
      setListing(next);
      setTyped(next.path);
      setError(null);
      setMissing(false);
    } catch (e) {
      setError(errorMessage(e));
    }
  };
  useEffect(() => {
    browse();
  }, []);

  const open = async (path: string, create = false) => {
    setOpening(true);
    try {
      onOpened(await api.openWorkspace(path, create));
    } catch (e) {
      const message = errorMessage(e);
      setMissing(message.endsWith("isn't a folder"));
      setError(message);
    } finally {
      setOpening(false);
    }
  };

  const choose = async () => {
    setChoosing(true);
    setError(null);
    try {
      const { path } = await api.chooseFolder();
      if (path) await open(path);
    } catch (e) {
      // Like on a machine with no display: the folders below still work
      setError(errorMessage(e));
      setBrowsing(true);
    } finally {
      setChoosing(false);
    }
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (typed.trim()) open(typed.trim());
  };

  const picker = (
    <>
        <header>
          <h2>{onCancel ? "Switch workspace" : "Pick a workspace"}</h2>
          <p className="muted small">
            The folder where your training environments live. The studio opens it again next time.
          </p>
        </header>

        <button className="button primary workspace-choose" onClick={choose} disabled={choosing || opening} autoFocus>
          {choosing ? "Waiting for the folder dialog…" : "Choose a folder…"}
        </button>

        {info.recent.length > 0 && (
          <section>
            <div className="nav-heading">Opened before</div>
            {info.recent.map((path) => (
              <button key={path} className="nav-item workspace-recent" disabled={opening} onClick={() => open(path)}>
                <span className="nav-name">{path.split("/").pop()}</span>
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
                onChange={(e) => {
                  setTyped(e.target.value);
                  setMissing(false);
                }}
                aria-label="Folder"
                {...NO_AUTOFILL}
              />
              <button className="button secondary" type="submit" disabled={opening || !typed.trim()}>
                Open
              </button>
            </div>
            {listing && (
              <ul className="folder-list">
                {listing.parent && (
                  <li>
                    <button type="button" onClick={() => browse(listing.parent!)}>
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
                <button className="link" onClick={() => open(typed.trim(), true)}>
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
