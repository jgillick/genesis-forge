// Picking the workspace: the folder that holds the studio's specs, code and runs
import { useEffect, useRef, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { WorkspaceInfo } from "../shared/api";
import { CrossIcon } from "../shared/CrossIcon";
import { Dialog } from "../shared/Dialog";
import { fileName } from "../shared/words";
import { FolderBrowser } from "./FolderBrowser";
import { useFolderListing } from "./useFolderListing";

// How the server's error ends when a path isn't a folder, from open_workspace in studio.py
const NOT_A_FOLDER = "isn't a folder";

const folderName = (path: string) => fileName(path) || path;

interface WorkspacePickerProps {
  info: WorkspaceInfo;
  onOpened: (info: WorkspaceInfo) => void;
  /** Keep the open workspace. Leave this out when there's no workspace to go back to. */
  onCancel?: () => void;
}

/**
 * Picks a workspace, with the system's folder dialog or from the ones opened before. If that dialog
 * can't open, you can type or browse to a folder on the page instead. The first time, the picker
 * fills the page. After that, it opens in a dialog to switch workspaces.
 */
export function WorkspacePicker({ info, onOpened, onCancel }: WorkspacePickerProps) {
  const [typed, setTyped] = useState("");
  const [error, setError] = useState<string | null>(null);
  // Whether the typed folder doesn't exist. The error then has a button to make it.
  const [missing, setMissing] = useState(false);
  const [opening, setOpening] = useState(false);
  // Whether the system's folder dialog is open
  const [choosing, setChoosing] = useState(false);
  // Whether to show the field and folder list on the page, since the system's dialog couldn't open
  const [browsing, setBrowsing] = useState(false);
  // The system's folder dialog stays open after the picker closes, and its answer shouldn't count then
  const isShown = useRef(false);
  useEffect(() => {
    isShown.current = true;
    return () => {
      isShown.current = false;
    };
  }, []);

  const { listing, browse } = useFolderListing((listed) => {
    setTyped(listed.path);
    setError(null);
    setMissing(false);
  }, setError);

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
      if (path && isShown.current) await open(path);
    } catch (error) {
      // A machine with no display can't open the dialog, so offer the folders on the page
      setError(errorMessage(error));
      setBrowsing(true);
    } finally {
      setChoosing(false);
    }
  };

  const picker = (
    <>
      <header className="workspace-head">
        <h2>{onCancel ? "Switch workspace" : "Pick a workspace"}</h2>
        <p className="muted small">
          The folder where your training environments live. The studio opens it again next time.
        </p>
      </header>

      <button
        className="button primary workspace-choose"
        onClick={chooseWithDialog}
        disabled={choosing || opening}
        // The dialog does this itself
        autoFocus={!onCancel}
      >
        {choosing ? "Waiting for the folder dialog…" : "Choose a folder…"}
      </button>

      {info.recent.length > 0 && (
        <section>
          <div className="nav-heading">Opened before</div>
          {info.recent.map((path) => (
            <button
              key={path}
              className="nav-item workspace-recent"
              disabled={choosing || opening}
              onClick={() => open(path)}
            >
              <span className="nav-name">{folderName(path)}</span>
              <span className="nav-path">{path}</span>
            </button>
          ))}
        </section>
      )}

      {browsing && (
        <FolderBrowser
          typed={typed}
          onType={(path) => {
            setTyped(path);
            setMissing(false);
          }}
          listing={listing}
          onBrowse={browse}
          opening={opening}
          onOpen={open}
        />
      )}

      {error && (
        <p className="bad small">
          {error}
          {missing && (
            <>
              {" "}
              <button className="link" onClick={() => open(typed.trim(), { create: true })}>
                Make it and open it
              </button>
            </>
          )}
        </p>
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
      {/* Last, because the browser gives a dialog's first button the focus */}
      <button className="icon-button workspace-close" aria-label="Close" onClick={onCancel}>
        <CrossIcon />
      </button>
    </Dialog>
  );
}
