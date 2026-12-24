import { useEffect, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { FolderListing } from "../shared/api";
import { useLatestRequest } from "../shared/useLatestRequest";

/**
 * The folders in one folder on the server's machine. It starts in the folder the server picks, and
 * `browse` lists another.
 */
export function useFolderListing(onListed: (listing: FolderListing) => void, onError: (message: string) => void) {
  const [listing, setListing] = useState<FolderListing | null>(null);
  const startRequest = useLatestRequest();

  const browse = async (path?: string) => {
    const isLatest = startRequest();
    try {
      const next = await api.folders(path);
      const isStale = !isLatest();
      if (isStale) return;
      setListing(next);
      onListed(next);
    } catch (error) {
      const stillWanted = isLatest();
      if (stillWanted) onError(errorMessage(error));
    }
  };
  useEffect(() => {
    browse();
    // Only when the picker first shows. After that, it opens the folders you click.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return { listing, browse };
}
