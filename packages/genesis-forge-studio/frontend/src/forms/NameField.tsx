import { KeyboardEvent, useContext, useId, useState } from "react";
import { NameOptionList } from "./NameOptionList";
import { NO_AUTOFILL } from "./autofill";
import { FormContext, pointing, useFieldLabel } from "./formContext";
import type { NameTarget } from "./formContext";
import { matching } from "./namePatterns";
import { exactPattern } from "../shared/names";

interface NameFieldProps {
  kind: NameTarget["kind"];
  value: unknown;
  onChange: (value: unknown) => void;
  /** Whether to write an empty field as None */
  nullable: boolean;
}

/** The name of one joint or link, or a pattern for it. It suggests the robot's as you type. */
export function NameField({ kind, value, onChange, nullable }: NameFieldProps) {
  const { names, pointAt } = useContext(FormContext);
  const label = useFieldLabel();
  const listId = useId();
  const text = typeof value === "string" ? value : "";
  // What you've typed since the list opened. The value that was there before doesn't filter it.
  const [query, setQuery] = useState<string | null>(null);
  const [activeIndex, setActiveIndex] = useState(-1);

  const allNames = names?.[kind] ?? [];
  const matched = matching(text, allNames);
  const isOneName = matched.length === 1 && exactPattern(matched[0]) === text;
  const options =
    query === null
      ? []
      : allNames
          .filter((name) => name.toLowerCase().includes(query.toLowerCase()))
          .map((name) => ({ pattern: exactPattern(name), label: name }));

  const open = () => {
    setQuery("");
    setActiveIndex(-1);
  };
  const close = () => {
    setQuery(null);
    pointAt?.("hover", null);
  };
  const pick = (pattern: string) => {
    onChange(pattern);
    close();
  };

  const onKeyDown = (event: KeyboardEvent) => {
    const isOpen = options.length > 0;
    switch (event.key) {
      case "ArrowDown":
        if (query === null) open();
        else setActiveIndex(Math.min(activeIndex + 1, options.length - 1));
        break;
      case "ArrowUp":
        setActiveIndex(Math.max(activeIndex - 1, -1));
        break;
      case "Enter":
        if (!options[activeIndex]) return;
        pick(options[activeIndex].pattern);
        break;
      case "Escape":
        if (!isOpen) return;
        close();
        break;
      default:
        return;
    }
    event.preventDefault();
  };

  return (
    <div className="names-field" {...pointing(pointAt, { kind, patterns: text ? [text] : [] })}>
      <div className="name-picker">
        <input
          className="input mono"
          {...NO_AUTOFILL}
          // It's empty when you've just chosen to set it
          autoFocus={value === ""}
          role="combobox"
          aria-label={label}
          aria-expanded={options.length > 0}
          aria-controls={listId}
          aria-activedescendant={options[activeIndex] ? `${listId}-${activeIndex}` : undefined}
          placeholder={`Find a ${kind}`}
          title="Pick one, or type a regular expression, matched against the whole name"
          value={text}
          onFocus={open}
          onChange={(event) => {
            onChange(event.target.value);
            setQuery(event.target.value);
            setActiveIndex(-1);
          }}
          onKeyDown={onKeyDown}
          onBlur={() => {
            close();
            // No name matches empty text
            if (nullable && value === "") onChange(null);
          }}
        />
        {options.length > 0 && (
          <NameOptionList
            id={listId}
            title={`The robot's ${kind}s`}
            kind={kind}
            options={options}
            activeIndex={activeIndex}
            onPick={pick}
          />
        )}
      </div>
      {text !== "" && allNames.length > 0 && !isOneName && (
        <p className="muted small">
          {matched.length ? `Matches ${matched.join(", ")}` : `None of the robot's ${kind}s match this`}
        </p>
      )}
    </div>
  );
}
