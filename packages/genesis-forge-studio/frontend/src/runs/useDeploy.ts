import { useEffect, useRef, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { Deployed, DeployContents } from "../shared/api";

/** An export that has been downloaded, and where to download it again */
export interface Download extends Deployed {
  url: string;
}

/** Have the browser save the file at a URL. */
function saveFile(url: string) {
  const link = document.createElement("a");
  link.href = url;
  link.download = "";
  link.click();
}

/** Exports a run for a robot, then downloads what was made. */
export function useDeploy(runId: string) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [download, setDownload] = useState<Download | null>(null);

  // An export takes a while, and the dialog may be closed by the time it's done
  const isOpen = useRef(false);
  useEffect(() => {
    isOpen.current = true;
    return () => {
      isOpen.current = false;
    };
  }, []);

  const deploy = async (checkpoint: string, contents: DeployContents) => {
    setBusy(true);
    setError(null);
    setDownload(null);
    try {
      const deployed = await api.deployRun(runId, checkpoint, contents);
      if (!isOpen.current) return;
      const url = api.deployedFileUrl(runId, checkpoint, deployed.file);
      saveFile(url);
      setDownload({ ...deployed, url });
    } catch (error) {
      setError(errorMessage(error));
    } finally {
      setBusy(false);
    }
  };

  return { deploy, busy, error, download };
}
