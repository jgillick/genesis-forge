import { useEffect, useRef } from "react";
import type { Choice } from "./pickerChoices";

/** The list of an open picker's choices. */
export function PickerOptions({
  options,
  value,
  query,
  tag,
  activeIndex,
  onActivate,
  onPick,
}: {
  options: Choice[];
  /** The name of the current choice, if there is one */
  value?: string;
  /** What is typed in the search field */
  query: string;
  tag: string | null;
  /** The highlighted option, which Enter takes */
  activeIndex: number;
  onActivate: (index: number) => void;
  onPick: (name: string) => void;
}) {
  const list = useRef<HTMLUListElement>(null);
  // Keep the highlighted choice in view
  useEffect(() => {
    list.current?.querySelector(".active")?.scrollIntoView({ block: "nearest" });
  }, [activeIndex]);

  // While you browse, show a heading for each group if there's more than one. While you type,
  // show one ranked list.
  const groups = new Set(options.filter((choice) => !choice.extra).map((choice) => choice.group));
  const showHeadings = !query && groups.size > 1;
  return (
    <ul className="fn-picker-list" id="fn-picker-list" role="listbox" aria-label="Choices" ref={list}>
      {options.length === 0 && (
        <li className="fn-picker-none">
          Nothing {tag ? `tagged ${tag} ` : ""}matches '{query}'.
        </li>
      )}
      {options.map((choice, index) => {
        const isCurrent = choice.name === value;
        const startsGroup = !choice.extra && choice.group !== options[index - 1]?.group;
        const states = [index === activeIndex && "active", isCurrent && "current", choice.extra && "write"];
        return (
          <li key={choice.name} role="presentation">
            {showHeadings && startsGroup && <div className="fn-picker-module">{choice.group}</div>}
            {/* The search field keeps the focus and handles the keys for the highlighted option */}
            {/* eslint-disable-next-line jsx-a11y/click-events-have-key-events, jsx-a11y/interactive-supports-focus */}
            <div
              id={`fn-option-${index}`}
              role="option"
              aria-selected={isCurrent}
              className={["fn-option", ...states].filter(Boolean).join(" ")}
              onPointerMove={() => onActivate(index)}
              onClick={() => onPick(choice.name)}
            >
              <span className="fn-option-name">
                <span>
                  {choice.extra ? `✎ ${choice.short}` : choice.short}
                  {query && choice.group && <span className="faint"> · {choice.group}</span>}
                </span>
                {choice.tags.length > 0 && <span className="fn-option-tags">{choice.tags.join(" · ")}</span>}
              </span>
              {choice.about && <span className="fn-option-about">{choice.about}</span>}
            </div>
          </li>
        );
      })}
    </ul>
  );
}
