import { itemSettingText } from "./itemText";
import { timeRange } from "./timelineLanes";

/** When an event happens, in words, like "every 4–8 s, for 0.1–0.3 s". */
export function EventTiming({ event }: { event: Record<string, unknown> }) {
  const interval = event.interval_range_s;
  const duration = event.duration_range_s;
  // An event without an interval only happens when code triggers it
  if (interval == null) return <span className="faint">on trigger</span>;
  const longestInterval = timeRange(interval)?.[1];
  if (longestInterval === 0 && duration == null) return <>every step</>;
  return (
    <>
      every {itemSettingText(interval)} s{duration != null && <>, for {itemSettingText(duration)} s</>}
    </>
  );
}
