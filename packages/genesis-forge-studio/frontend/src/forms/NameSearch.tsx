import { KeyboardEvent, useContext, useEffect, useId, useState } from "react";
import { NameOptionList } from "./NameOptionList";
import type { NamePickerProps } from "./NamePicker";
import { FormContext } from "./formContext";
import { searchNames } from "./nameOptions";
import type { NameOption } from "./nameOptions";

/** The open name picker: a search field, and the names and patterns that match. */
export function NameSearch({
  kind,
  names,
  taken,
  covered = [],
  onPick,
  title,
  onClose,
  onEscape,
}: NamePickerProps & {
  onClose: () => void;
  /** Close with the Escape key, which gives the focus back to the button */
  onEscape: () => void;
}) {
  const { pointAt } = useContext(FormContext);
  const [draft, setDraft] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const listId = useId();

  const choices = searchNames(kind, names, taken, covered, draft.trim());
  const currentIndex = Math.min(activeIndex, choices.length - 1);
  const current: NameOption | undefined = choices[currentIndex];
  const currentPattern = current?.pattern;

  // Highlight on the robot what Enter would add
  useEffect(() => {
    const target = currentPattern === undefined ? null : { kind, patterns: [currentPattern] };
    pointAt?.("focus", target);
    // pointAt and kind are left out, so this runs only when the search opens or the choice changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentPattern]);

  const stopPointing = () => {
    pointAt?.("focus", null);
    pointAt?.("hover", null);
  };
  const close = () => {
    stopPointing();
    onClose();
  };
  const pick = (pattern: string) => {
    onPick(pattern);
    close();
  };

  const onKeyDown = (event: KeyboardEvent) => {
    switch (event.key) {
      case "ArrowDown":
        setActiveIndex((index) => Math.min(index + 1, choices.length - 1));
        break;
      case "ArrowUp":
        setActiveIndex((index) => Math.max(index - 1, 0));
        break;
      case "Enter":
        if (!current) return;
        pick(current.pattern);
        break;
      case "Escape":
        stopPointing();
        onEscape();
        break;
      default:
        return;
    }
    event.preventDefault();
  };

  return (
    // Keep focus events from the field around the picker, which would highlight all of its names
    <div
      className="name-picker"
      onFocus={(event) => event.stopPropagation()}
      onBlur={(event) => event.stopPropagation()}
    >
      <input
        className="input mono"
        autoFocus
        role="combobox"
        aria-label={title}
        aria-expanded={choices.length > 0}
        aria-controls={listId}
        aria-activedescendant={current ? `${listId}-${currentIndex}` : undefined}
        placeholder={`A ${kind}, a group or a pattern`}
        title="Pick one, or type a regular expression, matched against the whole name"
        value={draft}
        onChange={(event) => {
          setDraft(event.target.value);
          setActiveIndex(0);
        }}
        onKeyDown={onKeyDown}
        // Close without adding the typed text. You may have typed it only to see which names match.
        onBlur={close}
      />
      {choices.length > 0 && (
        <NameOptionList
          id={listId}
          title={title}
          kind={kind}
          options={choices}
          activeIndex={currentIndex}
          onPick={pick}
        />
      )}
    </div>
  );
}
