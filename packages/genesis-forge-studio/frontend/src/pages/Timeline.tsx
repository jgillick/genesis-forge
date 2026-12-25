import { useMemo, useState } from "react";
import { useBuilder } from "../builder/BuilderContext";
import type { Registry, SpecData } from "../shared/api";
import { exampleLanes, timedEvents } from "./timelineLanes";

// The example episode's length when episodes have no limit
const OPEN_EPISODE_SEC = 20;

/** How long an episode can last, in seconds. Null means it has no limit. */
function episodeLimitSec(spec: SpecData, registry: Registry | null): number | null {
  const env = { ...registry?.defaults.env, ...spec.env };
  return (env.max_episode_length_sec as number | null | undefined) ?? null;
}

interface TimelineProps {
  /** The events, by name */
  items: Record<string, unknown>;
  selected: string | null;
  onSelect: (name: string) => void;
}

/**
 * An example episode that shows when each event happens. It helps to see how often events
 * overlap, and how much of an episode they fill.
 */
export function Timeline({ items, selected, onSelect }: TimelineProps) {
  const { spec, registry } = useBuilder();
  const episodeSec = episodeLimitSec(spec, registry);
  const shownSec = episodeSec ?? OPEN_EPISODE_SEC;
  const [seed, setSeed] = useState(1);
  // Compare the events as JSON, because every render makes a new list
  const eventsJson = JSON.stringify(timedEvents(items));
  const lanes = useMemo(() => exampleLanes(JSON.parse(eventsJson), shownSec, seed), [eventsJson, shownSec, seed]);
  if (!lanes.length) return null;
  const percent = (seconds: number) => `${(seconds / shownSec) * 100}%`;
  return (
    <section className="timeline">
      <header className="timeline-head">
        <span>
          One example episode
          {episodeSec === null && (
            <span className="muted"> (episodes have no limit, so {OPEN_EPISODE_SEC} s of one)</span>
          )}
        </span>
        <button className="link" onClick={() => setSeed(seed + 1)}>
          Another
        </button>
      </header>
      {lanes.map(({ key, spans, everyStep }) => (
        <button
          key={key}
          className={`timeline-lane${key === selected ? " selected" : ""}`}
          aria-pressed={key === selected}
          onClick={() => onSelect(key)}
        >
          <span className="timeline-name">{key}</span>
          <span className="timeline-track">
            {spans.map(([start, end], index) => {
              const isLasting = end > start;
              return (
                <span
                  key={index}
                  className={`timeline-mark${isLasting ? " lasting" : ""}`}
                  // At least 3px wide, so a short event can still be seen
                  style={{ left: percent(start), width: isLasting ? `max(3px, ${percent(end - start)})` : undefined }}
                  title={isLasting ? `${start.toFixed(1)}–${end.toFixed(1)} s` : `${start.toFixed(1)} s`}
                />
              );
            })}
          </span>
          <span className="timeline-count muted">{everyStep ? "all" : `${spans.length}×`}</span>
        </button>
      ))}
      <div className="timeline-axis">
        <span>0 s</span>
        <span>{shownSec} s</span>
      </div>
    </section>
  );
}
