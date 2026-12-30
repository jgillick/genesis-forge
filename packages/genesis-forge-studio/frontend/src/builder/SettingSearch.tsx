import { useMemo, useState } from "react";
import type { KeyboardEvent } from "react";
import { NO_AUTOFILL } from "../forms/autofill";
import { searchSpec } from "../parts/searchSpec";
import type { SearchHit } from "../parts/searchSpec";
import { useBuilder } from "./BuilderContext";

/** Finds anything in the spec, like a reward or one of its settings, and goes to it. */
export function SettingSearch() {
  const { spec, registry, rows, select } = useBuilder();
  const [query, setQuery] = useState("");
  const [isOpen, setIsOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const hits = useMemo(() => searchSpec(query, rows, spec, registry), [query, rows, spec, registry]);
  const isListOpen = isOpen && query.trim() !== "";

  const goTo = (hit: SearchHit) => {
    select(hit.selection, hit.setting ?? undefined);
    setQuery("");
    setIsOpen(false);
  };
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    switch (event.key) {
      case "ArrowDown":
      case "ArrowUp": {
        event.preventDefault();
        const step = event.key === "ArrowDown" ? 1 : -1;
        setActiveIndex((activeIndex + step + hits.length) % Math.max(hits.length, 1));
        break;
      }
      case "Enter":
        if (hits[activeIndex]) goTo(hits[activeIndex]);
        break;
      case "Escape":
        event.preventDefault();
        setQuery("");
        break;
    }
  };

  return (
    <div className="setting-search">
      <input
        className="input"
        type="search"
        role="combobox"
        aria-label="Find any setting"
        aria-expanded={isListOpen}
        aria-controls="setting-search-hits"
        aria-activedescendant={isListOpen && hits.length ? `setting-hit-${activeIndex}` : undefined}
        placeholder="Find any setting"
        value={query}
        onChange={(event) => {
          setQuery(event.target.value);
          setActiveIndex(0);
          setIsOpen(true);
        }}
        onFocus={() => setIsOpen(true)}
        onBlur={() => setIsOpen(false)}
        onKeyDown={onKeyDown}
        {...NO_AUTOFILL}
      />
      {isListOpen && (
        <ul className="popover setting-hits" id="setting-search-hits" role="listbox" aria-label="Settings found">
          {hits.map((hit, index) => (
            // The keys are handled by the field above, which keeps the focus
            // eslint-disable-next-line jsx-a11y/click-events-have-key-events
            <li
              key={hit.key}
              id={`setting-hit-${index}`}
              role="option"
              aria-selected={index === activeIndex}
              // Stops the field from losing the focus, which would close the list before the click
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => goTo(hit)}
            >
              <span>{hit.label}</span>
              <span className="muted small">{hit.place}</span>
            </li>
          ))}
          {!hits.length && <li className="muted">Nothing matches</li>}
        </ul>
      )}
    </div>
  );
}
