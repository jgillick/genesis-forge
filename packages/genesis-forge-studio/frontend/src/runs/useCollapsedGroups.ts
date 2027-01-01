import { useState } from "react";

const STORAGE_KEY = "gf-studio.collapsed-metric-groups";

/**
 * The names of the metric groups the user has collapsed. The browser remembers them, and they're the
 * same for every run of every experiment.
 */
export function useCollapsedGroups() {
  const [collapsed, setCollapsed] = useState<string[]>(readCollapsed);

  const toggle = (name: string) => {
    const others = collapsed.filter((other) => other !== name);
    const next = collapsed.includes(name) ? others : [...others, name];
    setCollapsed(next);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  };

  return { collapsed, toggle };
}

function readCollapsed(): string[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(saved) ? saved.filter((name) => typeof name === "string") : [];
  } catch {
    // What's saved isn't JSON, so start with every group open
    return [];
  }
}
