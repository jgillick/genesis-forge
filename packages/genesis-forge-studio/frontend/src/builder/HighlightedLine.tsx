import type { ReactNode } from "react";

// Matches a string and the colon after it if it's a key, or a number, or a literal
const TOKEN = /("(?:[^"\\]|\\.)*")(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|\b(true|false|null)\b/g;
// The keys that mark a value as the studio's own, like {"$ref": "actuators"}
const STUDIO_TAG = /^"\$(ref|fn|obj|tensor|code)"$/;

/** The CSS class that colors one match of TOKEN. */
function tokenClass([, quoted, colon, number]: RegExpMatchArray): string {
  if (quoted && colon) {
    const isStudioTag = STUDIO_TAG.test(quoted);
    return isStudioTag ? "j-tag" : "j-key";
  }
  if (quoted) return "j-str";
  return number ? "j-num" : "j-lit";
}

/** One line of JSON, with its keys, strings, numbers and literals in different colors. */
export function HighlightedLine({ line }: { line: string }) {
  const parts: ReactNode[] = [];
  let end = 0;
  for (const match of line.matchAll(TOKEN)) {
    const start = match.index ?? 0;
    if (start > end) parts.push(line.slice(end, start));
    const [token, quoted, colon] = match;
    parts.push(
      <span key={start} className={tokenClass(match)}>
        {quoted ?? token}
      </span>,
    );
    if (colon) parts.push(colon);
    end = start + token.length;
  }
  parts.push(line.slice(end));
  return <>{parts}</>;
}
