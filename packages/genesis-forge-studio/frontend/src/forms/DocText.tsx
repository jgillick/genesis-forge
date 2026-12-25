/**
 * A docstring as one paragraph. Its line breaks are dropped, since they only wrap the source.
 * Text in `backticks` is shown as code.
 */
export function DocText({ text }: { text: string }) {
  const oneLine = text.replace(/\s*\n\s*/g, " ");
  // Splitting on a captured group puts the text between backticks at the odd indexes
  const parts = oneLine.split(/`+([^`]+)`+/);
  return (
    <p className="doc">
      {parts.map((part, index) => {
        const isCode = index % 2 === 1;
        return isCode ? <code key={index}>{part}</code> : part;
      })}
    </p>
  );
}
