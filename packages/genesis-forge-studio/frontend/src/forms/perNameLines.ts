import { EVERY_NAME } from "./namePatterns";
import { blankCell } from "./perNameShape";
import type { Cell } from "./perNameShape";
import { isPlainObject, tagOf } from "../shared/json";

/** One line of per-joint values. The pattern is null for a single value that applies to every joint. */
type PerNameLine = [pattern: string | null, value: unknown];

/** The lines of per-joint values, and functions that change them. */
export function perNameLines(cell: Cell, value: unknown, onChange: (value: unknown) => void) {
  const isPerName = isPlainObject(value) && tagOf(value) === null;
  const lines: PerNameLine[] = isPerName ? Object.entries(value) : [[null, value ?? blankCell(cell)]];

  const write = (newLines: PerNameLine[]) => {
    const isSingleValue = newLines.length === 1 && newLines[0][0] === null;
    if (isSingleValue) {
      onChange(newLines[0][1]);
      return;
    }
    const named = newLines.map(([pattern, lineValue]) => [pattern ?? EVERY_NAME, lineValue]);
    onChange(Object.fromEntries(named));
  };

  const hasLine = (pattern: string) => lines.some(([existing]) => existing === pattern);

  const add = (pattern: string) => {
    const isTaken = hasLine(pattern);
    if (isTaken) return;
    // Start with a copy of the last line's value, since the new one is usually close to it
    const lastValue = lines[lines.length - 1]?.[1];
    const newValue = structuredClone(lastValue) ?? blankCell(cell);
    write([...lines, [pattern, newValue]]);
  };

  const rename = (from: string, to: string) => {
    const isTaken = hasLine(to);
    if (isTaken) return `'${to}' is already here.`;
    write(lines.map(([pattern, lineValue]) => [pattern === from ? to : pattern, lineValue]));
    return null;
  };

  const setLine = (index: number, newValue: unknown) =>
    write(lines.map(([pattern, lineValue], other) => [pattern, other === index ? newValue : lineValue]));

  const removeLine = (index: number) => write(lines.filter((_, other) => other !== index));

  return { lines, add, rename, setLine, removeLine };
}
