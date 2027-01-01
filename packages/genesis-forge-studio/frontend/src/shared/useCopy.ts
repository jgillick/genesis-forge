import { useState } from "react";

// How long a Copy button says whether it worked
const COPIED_MESSAGE_MS = 1500;

/**
 * For Copy buttons that say for a moment whether it worked. `target` is a name for each button, so
 * only the one clicked last says it.
 */
export function useCopy<Target extends string>() {
  // The last button clicked, and whether the browser allowed it
  const [copied, setCopied] = useState<{ target: Target; worked: boolean } | null>(null);

  const copy = async (target: Target, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied({ target, worked: true });
    } catch {
      setCopied({ target, worked: false });
    }
    setTimeout(() => setCopied(null), COPIED_MESSAGE_MS);
  };
  /** What a button says now. `label` is what it says before it's clicked. */
  const copyLabel = (target: Target, label: string) => {
    if (copied?.target !== target) return label;
    return copied.worked ? "Copied" : "Couldn't copy";
  };

  return { copy, copyLabel };
}
