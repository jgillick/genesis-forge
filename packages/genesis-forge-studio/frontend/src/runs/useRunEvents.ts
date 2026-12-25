import { useEffect, useState } from "react";
import { api } from "../shared/api";
import type { Run, Video } from "../shared/api";

// How many lines of output to keep
const MAX_LOG_LINES = 1000;

/** Lines of a run's output. `count` is how many the run has printed, up to the last line here. */
interface LogMessage {
  lines: string[];
  count: number;
}

/**
 * A run, its output and its newest video, which the server sends as they happen. `onChange` gets
 * the run each time it changes.
 */
export function useRunEvents(initial: Run, onChange: (run: Run) => void) {
  const [run, setRun] = useState(initial);
  const [lines, setLines] = useState<string[]>([]);
  const [latestVideo, setLatestVideo] = useState<Video | null>(null);

  useEffect(() => {
    // How many lines of the log are on the page. The server sends the log again after a
    // reconnect, so this is used to skip lines already shown.
    let seen = 0;
    const events = new EventSource(api.eventsUrl(initial.id));
    events.addEventListener("run", (event) => {
      const next = JSON.parse(event.data) as Run;
      setRun(next);
      onChange(next);
    });
    events.addEventListener("log", (event) => {
      const { lines: sent, count } = JSON.parse(event.data) as LogMessage;
      const countBeforeSent = count - sent.length;
      const alreadyShown = Math.max(0, seen - countBeforeSent);
      const added = sent.slice(alreadyShown);
      seen = Math.max(seen, count);
      setLines((current) => [...current, ...added].slice(-MAX_LOG_LINES));
    });
    events.addEventListener("video", (event) => setLatestVideo(JSON.parse(event.data) as Video));
    return () => events.close();
  }, [initial.id, onChange]);

  return { run, lines, latestVideo };
}
