// When a manager's events happen in an example episode
import { isPlainObject } from "../shared/json";

// Only draw this many of each event, in case it happens very often
const MAX_EXAMPLE_EVENTS = 200;
// The shortest time from one event to the next
const MIN_EVENT_GAP_SEC = 0.01;

/** A time range's low and high ends, in seconds. */
type TimeRange = [low: number, high: number];

/** A setting as a time range, or null if it isn't one. A single number is both ends. */
export function timeRange(value: unknown): TimeRange | null {
  if (typeof value === "number") return [value, value];
  const isPair = Array.isArray(value) && value.length === 2 && value.every((end) => typeof end === "number");
  return isPair ? (value as TimeRange) : null;
}

/** An event that happens at random intervals. */
interface TimedEvent {
  key: string;
  interval: TimeRange;
  /** Null for an event that happens all at once */
  duration: TimeRange | null;
}

/** When one event happens in the example episode. */
interface TimelineLane {
  key: string;
  /** Each time it happens, as its start and end in seconds */
  spans: [start: number, end: number][];
  everyStep: boolean;
}

export function timedEvents(items: Record<string, unknown>): TimedEvent[] {
  return Object.entries(items).flatMap(([key, item]) => {
    const isItem = isPlainObject(item);
    if (!isItem) return [];
    const interval = timeRange(item.interval_range_s);
    const duration = timeRange(item.duration_range_s);
    return interval ? [{ key, interval, duration }] : [];
  });
}

/**
 * A small random number generator, for numbers from 0 to 1. The same seed always gives the same
 * numbers. The constants are the usual ones for a linear congruential generator.
 */
function seededRandom(seed: number): () => number {
  const modulus = 2 ** 31;
  // Spreads out seeds that are close together, like 1 and 2
  let state = seed * 2654435761;
  return () => {
    state = (state * 1103515245 + 12345) % modulus;
    return state / modulus;
  };
}

/** Pick when each event happens in one episode, from its ranges, as the event manager does. */
export function exampleLanes(events: TimedEvent[], episodeSec: number, seed: number): TimelineLane[] {
  const random = seededRandom(seed);
  const pickFrom = ([low, high]: TimeRange) => low + random() * (high - low);
  return events.map(({ key, interval, duration }) => {
    const longestInterval = interval[1];
    // With no wait and no duration, the event happens every step, so draw it as a solid line
    if (longestInterval <= 0 && !duration) return { key, spans: [[0, episodeSec]], everyStep: true };
    const spans: TimelineLane["spans"] = [];
    let start = pickFrom(interval);
    while (start < episodeSec && spans.length < MAX_EXAMPLE_EVENTS) {
      const lasts = duration ? pickFrom(duration) : 0;
      const end = start + lasts;
      spans.push([start, Math.min(end, episodeSec)]);
      // The wait for the next one starts when this one ends
      start = end + Math.max(pickFrom(interval), MIN_EVENT_GAP_SEC);
    }
    return { key, spans, everyStep: false };
  });
}
