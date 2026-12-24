// Pick from a long list by typing, or by browsing one tag, like "posture". Typing also searches
// each choice's description, so "tilt" finds the reward "flat_orientation_l2".
import { CSSProperties, KeyboardEvent, useContext, useEffect, useMemo, useRef, useState } from "react";
import type { FunctionInfo } from "../shared/api";
import { FormContext, WRITE_YOUR_OWN } from "./formContext";
import { aboutOf, fitsCategory, moduleOf } from "../shared/spec";
import { FUNCTION_KINDS } from "../code/templates";

export interface Choice {
  /** The value onPick gets, like the registry name "rewards.base_height", or WRITE_YOUR_OWN */
  name: string;
  /** The name shown in the list */
  short: string;
  /** The heading above it when you browse the list, like its module */
  group: string;
  about: string;
  tags: string[];
  /** The text a search looks in, in lower case: the name, group, tags and whole docstring */
  text: string;
  /** Shown apart from the others, at the end of the list, like writing your own */
  extra?: boolean;
}

interface PickerProps {
  choices: Choice[];
  /** The name of the current choice, if there is one */
  value?: string;
  /** The button's text while nothing is picked, like "+ Add a reward…" */
  placeholder: string;
  onPick: (name: string) => void;
  className?: string;
  /** The placeholder of the empty search field */
  searchHint?: string;
  /**
   * Position the list against the window instead of the picker. Use it inside something that
   * scrolls, like the outline, which would cut the list off. The list opens upward when there's
   * no room below.
   */
  floating?: boolean;
}

/** The room a floating list needs below the picker to open downward */
const FLOATING_ROOM_PX = 380;
/** The space between the picker and a floating list */
const FLOATING_GAP_PX = 4;

/** Where to put a floating list: below the picker if there's room, or above it. */
function floatingPlace(picker: DOMRect): CSSProperties {
  const roomBelow = window.innerHeight - picker.bottom;
  const vertical =
    roomBelow >= FLOATING_ROOM_PX
      ? { top: picker.bottom + FLOATING_GAP_PX }
      : { top: "auto", bottom: window.innerHeight - picker.top + FLOATING_GAP_PX };
  return { position: "fixed", left: picker.left, ...vertical };
}

/** Every tag the choices have, the most used first. */
function tagsByUse(choices: Choice[]): string[] {
  const counts = new Map<string, number>();
  for (const tag of choices.flatMap((choice) => choice.tags)) {
    counts.set(tag, (counts.get(tag) ?? 0) + 1);
  }
  const byUse = [...counts].sort(
    ([firstTag, firstCount], [secondTag, secondCount]) => secondCount - firstCount || firstTag.localeCompare(secondTag),
  );
  return byUse.map(([tag]) => tag);
}

/** The choices that contain every word typed. Those with all the words in their name come first. */
function searchChoices(choices: Choice[], query: string): Choice[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return choices;
  const isInName = (choice: Choice) => words.every((word) => choice.name.toLowerCase().includes(word));
  const found = choices.filter((choice) => words.every((word) => choice.text.includes(word)));
  const foundByName = found.filter(isInName);
  const foundByText = found.filter((choice) => !isInName(choice));
  return [...foundByName, ...foundByText];
}

/** A button that opens into a search over the choices, with their tags to browse by. */
export function Picker({
  choices,
  value,
  placeholder,
  onPick,
  className = "",
  searchHint = "Type to find one, by name or by what it does",
  floating = false,
}: PickerProps) {
  const [open, setOpen] = useState(false);
  const [place, setPlace] = useState<CSSProperties | undefined>(undefined);
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const [tag, setTag] = useState<string | null>(null);
  // Escape puts the focus back on the button. Clicking elsewhere leaves it where you clicked.
  const [focusButton, setFocusButton] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLUListElement>(null);

  const tags = useMemo(() => tagsByUse(choices), [choices]);
  const shown = useMemo(() => {
    const tagged = tag ? choices.filter((choice) => choice.tags.includes(tag)) : choices;
    return searchChoices(tagged, query);
  }, [choices, query, tag]);

  // Close when you press outside the picker
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent) => {
      const isInside = root.current?.contains(event.target as Node) ?? true;
      if (!isInside) close();
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open]);
  // Keep the highlighted choice in view
  useEffect(() => {
    list.current?.querySelector(".active")?.scrollIntoView({ block: "nearest" });
  }, [activeIndex, open]);

  const start = () => {
    const pickerBox = root.current?.getBoundingClientRect();
    if (floating && pickerBox) setPlace(floatingPlace(pickerBox));
    setFocusButton(false);
    setOpen(true);
    // Highlight the current choice, so the arrow keys start from it
    const currentIndex = choices.findIndex((choice) => choice.name === value);
    setActiveIndex(Math.max(0, currentIndex));
  };
  const close = () => {
    setOpen(false);
    setQuery("");
    setTag(null);
  };
  const pick = (choice: Choice | undefined) => {
    if (!choice) return;
    close();
    onPick(choice.name);
  };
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
        pick(shown[activeIndex]);
        break;
      case "Escape":
        event.preventDefault();
        setFocusButton(true);
        close();
        break;
      case "Tab":
        close();
        break;
    }
  };
  const onButtonKeyDown = (event: KeyboardEvent) => {
    const opensList = event.key === "ArrowDown" || event.key === "Enter" || event.key === " ";
    if (!opensList) return;
    event.preventDefault();
    event.stopPropagation();
    start();
  };

  const current = choices.find((choice) => choice.name === value);
  // While you browse, show a heading for each group if there's more than one. While you type,
  // show one ranked list.
  const groups = new Set(shown.filter((choice) => !choice.extra).map((choice) => choice.group));
  const showHeadings = !query && groups.size > 1;
  return (
    <div className={`fn-picker ${className}`} ref={root}>
      {open ? (
        <input
          className="input fn-picker-search"
          autoFocus
          role="combobox"
          aria-label={searchHint}
          aria-expanded
          aria-controls="fn-picker-list"
          aria-activedescendant={shown[activeIndex] ? `fn-option-${activeIndex}` : undefined}
          placeholder={current ? current.short : searchHint}
          value={query}
          onChange={(event) => search(event.target.value)}
          onKeyDown={onSearchKeyDown}
          autoComplete="off"
        />
      ) : (
        <button
          className={`input fn-picker-button${current ? " mono" : ""}`}
          autoFocus={focusButton}
          onClick={start}
          onKeyDown={onButtonKeyDown}
          title={current?.about}
        >
          {current ? current.short : value || placeholder}
        </button>
      )}
      {open && (
        <div className="fn-picker-pop" style={place}>
          {tags.length > 1 && (
            // Keep the focus in the search field when a tag is pressed, so you can keep typing
            <div
              className="fn-picker-tags"
              role="group"
              aria-label="Show only one tag"
              onPointerDown={(event) => event.preventDefault()}
            >
              {tags.map((name) => (
                <button
                  key={name}
                  className={name === tag ? "on" : ""}
                  aria-pressed={name === tag}
                  onClick={() => toggleTag(name)}
                >
                  {name}
                </button>
              ))}
            </div>
          )}
          <ul className="fn-picker-list" id="fn-picker-list" role="listbox" aria-label="Choices" ref={list}>
            {shown.length === 0 && (
              <li className="fn-picker-none">
                Nothing {tag ? `tagged ${tag} ` : ""}matches '{query}'.
              </li>
            )}
            {shown.map((choice, index) => {
              const isCurrent = choice.name === value;
              const startsGroup = !choice.extra && choice.group !== shown[index - 1]?.group;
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
                    onPointerMove={() => setActiveIndex(index)}
                    onClick={() => pick(choice)}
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
        </div>
      )}
    </div>
  );
}

/** A function of the catalog as a choice in the list. */
function functionChoice(name: string, info: FunctionInfo): Choice {
  const module = moduleOf(name);
  const tags = info.tags ?? [];
  return {
    name,
    short: module ? name.slice(module.length + 1) : name,
    group: module,
    about: aboutOf(info.doc),
    tags,
    text: `${name} ${tags.join(" ")} ${info.doc ?? ""}`.toLowerCase(),
  };
}

/** The choice that opens the code editor on a new function. */
function writeYourOwnChoice(noun: string): Choice {
  const label = `Write your own ${noun}…`;
  return {
    name: WRITE_YOUR_OWN,
    short: label,
    group: "",
    about: "A new function in your own module, from a template",
    tags: [],
    text: label.toLowerCase(),
    extra: true,
  };
}

type FnPickerProps = Pick<PickerProps, "value" | "placeholder" | "onPick" | "className"> & {
  /** The kind of function to offer, like "reward", or "any" */
  category: string;
};

/** Picks an MDP function of one category, or writing your own. */
export function FnPicker({ category, ...pickerProps }: FnPickerProps) {
  const { registry, code } = useContext(FormContext);
  const choices = useMemo(() => {
    const offered = Object.entries(registry?.functions ?? {})
      .filter(([, info]) => !info.deprecated && fitsCategory(info.category, category))
      .map(([name, info]) => functionChoice(name, info));
    const kind = FUNCTION_KINDS[category];
    if (kind && code) offered.push(writeYourOwnChoice(kind.noun));
    return offered;
  }, [registry, code, category]);
  return <Picker choices={choices} {...pickerProps} />;
}
