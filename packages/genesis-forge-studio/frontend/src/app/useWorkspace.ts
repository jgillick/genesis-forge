import { useCallback, useEffect, useState } from "react";
import { api, errorMessage, setShownWorkspace } from "../shared/api";
import type { WorkspaceInfo } from "../shared/api";
import { REFRESH_MS } from "./refresh";
import type { UnsavedEdits } from "./useUnsavedEdits";

/** The workspace the page shows. It's null until the server replies. */
export function useWorkspace(onError: (message: string) => void) {
  const [workspaceInfo, setWorkspaceInfo] = useState<WorkspaceInfo | null>(null);

  const showWorkspace = useCallback((info: WorkspaceInfo) => {
    setShownWorkspace(info.workspace);
    setWorkspaceInfo(info);
  }, []);

  useEffect(() => {
    const loadWorkspace = async () => {
      try {
        const info = await api.workspace();
        showWorkspace(info);
      } catch (error) {
        onError(errorMessage(error));
      }
    };
    loadWorkspace();
  }, [showWorkspace, onError]);

  /**
   * Take a new reply about the same workspace. Whether it needs trust changes when code is added
   * to it, or when it's trusted in another tab.
   */
  const updateTrust = useCallback((info: WorkspaceInfo) => {
    setWorkspaceInfo((shown) => (shown?.needs_trust === info.needs_trust ? shown : info));
  }, []);

  return { workspaceInfo, showWorkspace, updateTrust };
}

interface WorkspaceChecks {
  /** The path of the workspace the page shows */
  workspace: string | null | undefined;
  hasEdits: UnsavedEdits["hasEdits"];
  /** Called with each reply about this same workspace */
  onTrustChange: (info: WorkspaceInfo) => void;
  onSwitched: (info: WorkspaceInfo) => void;
  onError: (message: string) => void;
}

/** Keeps the page on the workspace the server has open. Another tab or an AI assistant can switch it too. */
export function useWorkspaceChecks({ workspace, hasEdits, onTrustChange, onSwitched, onError }: WorkspaceChecks) {
  useEffect(() => {
    if (!workspace) return;
    const checkWorkspace = async () => {
      const info = await api.workspace().catch(() => null);
      if (!info) return;
      if (info.workspace === workspace) {
        onTrustChange(info);
        return;
      }
      if (hasEdits.current) {
        onError(
          `The studio switched to ${info.workspace}, so your edits here can't be saved. Switch back to ${workspace} to save them.`,
        );
        return;
      }
      onSwitched(info);
    };
    const timer = setInterval(checkWorkspace, REFRESH_MS);
    return () => clearInterval(timer);
  }, [workspace, hasEdits, onTrustChange, onSwitched, onError]);
}
