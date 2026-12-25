// Colors of a spec, as numbers from 0 to 1, and of a color input, as "#rrggbb"

/** The highest value of a channel in a "#rrggbb" color */
const MAX_BYTE = 255;

/** Where red, green and blue start in a "#rrggbb" color */
const HEX_CHANNEL_STARTS = [1, 3, 5];

/** Rounds a channel to three decimals, so the spec doesn't fill up with digits */
const CHANNEL_PRECISION = 1000;

/** A color channel from 0 to 1 as two hex digits. */
function channelToHex(channel: number): string {
  const clamped = Math.min(1, Math.max(0, channel));
  const byte = Math.round(clamped * MAX_BYTE);
  return byte.toString(16).padStart(2, "0");
}

/** An RGBA color, from 0 to 1, as the "#rrggbb" a color input takes. Leaves out the alpha. */
export function toHex(color: number[]): string {
  const channels = color.slice(0, 3).map(channelToHex);
  return `#${channels.join("")}`;
}

/** The "#rrggbb" of a color input as an RGBA color, from 0 to 1. */
export function fromHex(hex: string, alpha: number): number[] {
  const channels = HEX_CHANNEL_STARTS.map((start) => {
    const byte = parseInt(hex.slice(start, start + 2), 16);
    return Math.round((byte / MAX_BYTE) * CHANNEL_PRECISION) / CHANNEL_PRECISION;
  });
  return [...channels, alpha];
}
