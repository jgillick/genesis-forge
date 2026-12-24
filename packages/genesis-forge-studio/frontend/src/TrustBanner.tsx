// Asks before the studio runs Python that came with the workspace
import { useState } from "react";
import { api, errorMessage } from "./api";
import type { WorkspaceInfo } from "./api";

interface TrustBannerProps {
  /** The path of the workspace that's open */
  workspace: string;
  onTrusted: (info: WorkspaceInfo) => void;
}

export function TrustBanner({ workspace, onTrusted }: TrustBannerProps) {
  const [error, setError] = useState<string | null>(null);

  const trust = async () => {
    setError(null);
    try {
      onTrusted(await api.trustWorkspace(workspace));
    } catch (reason) {
      setError(errorMessage(reason));
    }
  };

  return (
    <div className="banner trust" role="alert">
      <div>
        <strong>Do you trust the code in this workspace?</strong>
        <p>
          <span className="mono">{workspace}</span> has Python code, or specs that use some. The studio runs it when you
          open, check or train an experiment, so only trust it if you know where it came from. Until then, you can look
          around, but not train.
        </p>
        {error && <p className="bad">Couldn't trust it: {error}</p>}
      </div>
      <button className="button primary" onClick={trust}>
        Trust
      </button>
    </div>
  );
}
