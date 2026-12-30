import { useEffect, useRef } from "react";
import type { Run } from "../shared/api";
import { groupRuns } from "./runDays";
import { RunMenuRow } from "./RunMenuRow";

interface RunMenuListProps {
  runs: Run[];
  selectedId: string;
  onPick: (id: string) => void;
}

/** Every run, under the day it was started. It opens scrolled to the selected one. */
export function RunMenuList({ runs, selectedId, onPick }: RunMenuListProps) {
  const list = useRef<HTMLElement>(null);
  useEffect(() => {
    list.current?.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest" });
  }, []);

  return (
    <nav ref={list} aria-label="Runs">
      {groupRuns(runs).map((group) => (
        <div key={group.heading} className="nav-group">
          <div className="nav-heading">{group.heading}</div>
          {group.runs.map((run) => (
            <RunMenuRow key={run.id} run={run} isSelected={run.id === selectedId} onPick={() => onPick(run.id)} />
          ))}
        </div>
      ))}
    </nav>
  );
}
