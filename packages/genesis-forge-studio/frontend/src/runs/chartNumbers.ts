// How a chart writes its numbers

// Values closer to 0 than the first, or as large as the second, are written like 1.5e-5
const SCIENTIFIC_BELOW = 1e-3;
const SCIENTIFIC_FROM = 1e6;
const MAX_TICK_DECIMALS = 8;
const MAX_TICK_EXPONENT_DECIMALS = 6;

const needsScientific = (magnitude: number) => magnitude < SCIENTIFIC_BELOW || magnitude >= SCIENTIFIC_FROM;

/** The power of ten a positive number is written with, like -5 for 2e-5. */
const exponentOf = (value: number) => Math.floor(Math.log10(value));

/**
 * A tick on the y axis, with just enough digits to tell it from the next one. For a learning rate
 * of 1e-5 with ticks 1e-7 apart, that's 1.00e-5 and 1.01e-5, rather than 0 and 0.
 */
export function formatTick(value: number, increment: number): string {
  if (value === 0) return "0";
  const magnitude = Math.abs(value);
  const incrementExponent = exponentOf(increment);
  const isScientific = needsScientific(magnitude);
  if (isScientific) {
    const digits = Math.max(0, exponentOf(magnitude) - incrementExponent);
    return value.toExponential(Math.min(digits, MAX_TICK_EXPONENT_DECIMALS));
  }
  const decimals = Math.max(0, -incrementExponent);
  return value.toFixed(Math.min(decimals, MAX_TICK_DECIMALS));
}

/** A point's value, for the tooltip and the chart's heading. */
export function formatValue(value: number): string {
  const magnitude = Math.abs(value);
  const isScientific = magnitude !== 0 && needsScientific(magnitude);
  if (isScientific) return value.toExponential(2);
  return value.toLocaleString(undefined, { maximumFractionDigits: magnitude < 1 ? 4 : 2 });
}
