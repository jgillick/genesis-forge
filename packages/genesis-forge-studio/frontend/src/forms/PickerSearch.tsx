import { CSSProperties, KeyboardEvent, useMemo, useState } from "react";
import type { PickerProps } from "./Picker";
import { PickerOptions } from "./PickerOptions";
import { PickerTags } from "./PickerTags";
import { searchChoices } from "./pickerChoices";
import type { Choice } from "./pickerChoices";

/** An open picker: the search field, the tags, and the choices that match. */
export function PickerSearch({
  choices,
  value,
  searchHint,
  place,
  onPick,
  onClose,
  onEscape,
}: Pick<PickerProps, "choices" | "value" | "onPick"> & {
  searchHint: string;
  /** Where to put a floating list */
  place?: CSSProperties;
  onClose: () => void;
  /** Close with the Escape key, which gives the focus back to the button */
  onEscape: () => void;
}) {
  const currentIndex = choices.findIndex((choice) => choice.name === value);
  const current: Choice | undefined = choices[currentIndex];
  const [query, setQuery] = useState("");
  const [tag, setTag] = useState<string | null>(null);
  // Start on the current choice, so the arrow keys move from there
  const [activeIndex, setActiveIndex] = useState(Math.max(0, currentIndex));

  const shown = useMemo(() => {
    const tagged = tag ? choices.filter((choice) => choice.tags.includes(tag)) : choices;
    return searchChoices(tagged, query);
  }, [choices, query, tag]);

  const active: Choice | undefined = shown[activeIndex];

  const search = (text: string) => {
    setQuery(text);
    setActiveIndex(0);
  };
  const toggleTag = (pressed: string) => {
    setTag(pressed === tag ? null : pressed);
    setActiveIndex(0);
  };
  const moveHighlight = (step: 1 | -1) =>
    setActiveIndex((index) => (index + step + shown.length) % Math.max(shown.length, 1));

  const onSearchKeyDown = (event: KeyboardEvent) => {
    // Stop keys here, so the page doesn't also act on Esc or the arrows
    event.stopPropagation();
    switch (event.key) {
      case "ArrowDown":
        event.preventDefault();
        moveHighlight(1);
        break;
      case "ArrowUp":
        event.preventDefault();
        moveHighlight(-1);
        break;
      case "Enter":
        event.preventDefault();
        if (active) onPick(active.name);
        break;
      case "Escape":
        event.preventDefault();
        onEscape();
        break;
      case "Tab":
        onClose();
        break;
    }
  };
  return (
    <>
      <input
        className="input fn-picker-search"
        autoFocus
        role="combobox"
        aria-label={searchHint}
        aria-expanded
        aria-controls="fn-picker-list"
        aria-activedescendant={active ? `fn-option-${activeIndex}` : undefined}
        placeholder={current ? current.short : searchHint}
        value={query}
        onChange={(event) => search(event.target.value)}
        onKeyDown={onSearchKeyDown}
        autoComplete="off"
      />
      <div className="fn-picker-pop" style={place}>
        <PickerTags choices={choices} tag={tag} onToggle={toggleTag} />
        <PickerOptions
          options={shown}
          value={value}
          query={query}
          tag={tag}
          activeIndex={activeIndex}
          onActivate={setActiveIndex}
          onPick={onPick}
        />
      </div>
    </>
  );
}
