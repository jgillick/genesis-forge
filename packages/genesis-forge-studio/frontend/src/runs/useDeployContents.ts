import { useState } from "react";
import type { DeployContents } from "../shared/api";

const STORAGE_KEY = "gf-studio.deploy-contents";

/** What to download when deploying a run. The browser remembers it for the next time. */
export function useDeployContents() {
  const [contents, setContents] = useState(savedContents);

  const pickContents = (picked: DeployContents) => {
    setContents(picked);
    try {
      localStorage.setItem(STORAGE_KEY, picked);
    } catch {
      // The browser blocks storage, so the choice lasts until the dialog closes
    }
  };

  return { contents, pickContents };
}

function savedContents(): DeployContents {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    return saved === "bundle" ? "bundle" : "starter_kit";
  } catch {
    return "starter_kit";
  }
}
