interface CopyRowProps {
  text: string;
  /** What the button says, like "Copy" or "Copied" */
  buttonLabel: string;
  onCopy: () => void;
}

/** A long line of text, like a path or a command, with a button to copy it. */
export function CopyRow({ text, buttonLabel, onCopy }: CopyRowProps) {
  return (
    <div className="trained-with-row">
      <span className="mono path" title={text}>
        <span dir="ltr">{text}</span>
      </span>
      <button className="button secondary small" onClick={onCopy}>
        {buttonLabel}
      </button>
    </div>
  );
}
