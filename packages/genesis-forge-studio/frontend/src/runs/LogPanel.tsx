import { useEffect, useRef, useState } from "react";
import type { UIEvent } from "react";

// Follow new output while the log is scrolled to within this distance of its end
const LOG_FOLLOW_SLACK_PX = 24;

/** The run's output, closed until the user opens it. */
export function LogPanel({ lines }: { lines: string[] }) {
  const [open, setOpen] = useState(false);
  const pre = useRef<HTMLPreElement>(null);
  // Whether the log is scrolled to its end, so it should follow new output
  const following = useRef(true);

  // Keep the newest output in view, unless the user has scrolled up
  useEffect(() => {
    const element = pre.current;
    if (element && following.current) element.scrollTop = element.scrollHeight;
  }, [lines, open]);

  const onScroll = (event: UIEvent<HTMLPreElement>) => {
    const { scrollHeight, scrollTop, clientHeight } = event.currentTarget;
    const distanceFromEnd = scrollHeight - scrollTop - clientHeight;
    following.current = distanceFromEnd < LOG_FOLLOW_SLACK_PX;
  };

  return (
    <div className="panel log-panel">
      <button className="panel-title as-button" onClick={() => setOpen(!open)} aria-expanded={open}>
        <h3>Output</h3>
        <span className="muted">{open ? "Hide" : `Show (${lines.length} lines)`}</span>
      </button>
      {open && (
        <pre ref={pre} onScroll={onScroll}>
          {lines.join("\n") || "No output yet."}
        </pre>
      )}
    </div>
  );
}
