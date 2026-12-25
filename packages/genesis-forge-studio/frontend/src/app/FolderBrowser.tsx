import type { FormEvent } from "react";
import { NO_AUTOFILL } from "../forms/autofill";
import type { FolderListing } from "../shared/api";

interface FolderBrowserProps {
  /** What's in the path field */
  typed: string;
  onType: (path: string) => void;
  /** The folders to list, or null until they load */
  listing: FolderListing | null;
  onBrowse: (path: string) => void;
  /** Whether a workspace is being opened */
  opening: boolean;
  onOpen: (path: string) => void;
}

/** A field to type a workspace's folder in, and a list of folders to click through to it. */
export function FolderBrowser({ typed, onType, listing, onBrowse, opening, onOpen }: FolderBrowserProps) {
  const path = typed.trim();
  const parent = listing?.parent;
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (path) onOpen(path);
  };

  return (
    <form className="workspace-browse" onSubmit={submit}>
      <div className="nav-heading">Or type or browse to one</div>
      <div className="workspace-path">
        <input
          className="input mono"
          value={typed}
          onChange={(event) => onType(event.target.value)}
          aria-label="Folder"
          {...NO_AUTOFILL}
        />
        <button className="button secondary" type="submit" disabled={opening || !path}>
          Open
        </button>
      </div>
      {listing && (
        <ul className="folder-list">
          {parent && (
            <li>
              <button type="button" onClick={() => onBrowse(parent)}>
                ‹ Up
              </button>
            </li>
          )}
          {listing.folders.map((name) => (
            <li key={name}>
              <button type="button" onClick={() => onBrowse(`${listing.path}/${name}`)}>
                {name}
              </button>
            </li>
          ))}
          {!listing.folders.length && <li className="muted small">No folders in it.</li>}
        </ul>
      )}
    </form>
  );
}
