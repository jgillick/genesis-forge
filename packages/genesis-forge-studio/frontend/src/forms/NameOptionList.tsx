import { useContext, useEffect, useRef } from "react";
import { FormContext } from "./formContext";
import type { NameTarget } from "./formContext";
import type { NameOption } from "./nameOptions";

/** The list of names and patterns under the search field. */
export function NameOptionList({
  id,
  title,
  kind,
  options,
  activeIndex,
  onPick,
}: {
  /** The id of the list. An option's id is the list's id with the option's index. */
  id: string;
  title: string;
  kind: NameTarget["kind"];
  options: NameOption[];
  /** The option that Enter takes */
  activeIndex: number;
  onPick: (pattern: string) => void;
}) {
  const { pointAt } = useContext(FormContext);
  // The arrow keys can highlight an option that's scrolled out of view
  const active = useRef<HTMLLIElement>(null);
  useEffect(() => active.current?.scrollIntoView?.({ block: "nearest" }), [activeIndex]);
  return (
    <ul className="typeahead" role="listbox" id={id} aria-label={title}>
      {options.map((option, index) => (
        <li
          key={option.pattern}
          ref={index === activeIndex ? active : undefined}
          id={`${id}-${index}`}
          role="option"
          aria-selected={index === activeIndex}
          className={index === activeIndex ? "active" : undefined}
          // Pick on mouse down, because the input's blur closes the list before a click
          onMouseDown={(event) => {
            event.preventDefault();
            onPick(option.pattern);
          }}
          onMouseEnter={() => pointAt?.("hover", { kind, patterns: [option.pattern] })}
          onMouseLeave={() => pointAt?.("hover", null)}
        >
          <span className="mono">{option.typed ? `Add pattern ${option.label}` : option.label}</span>
          {option.note !== undefined && <span className="match-count">{option.note}</span>}
        </li>
      ))}
    </ul>
  );
}
