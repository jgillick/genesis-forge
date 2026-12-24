// Picking from a long list by typing. There are dozens of rewards alone, and a name like
// "flat_orientation_l2" is found as easily by "tilt" or "level", which are in what it does.
// Or by browsing one tag, like "posture", which its docstring ends with.
import {
  CSSProperties,
  KeyboardEvent,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { FormContext, WRITE_YOUR_OWN } from "./formContext";
import { aboutOf, fitsCategory } from "./spec";
import { FUNCTION_KINDS } from "./templates";

export interface Choice {
  /** What's picked, like the registry name "rewards.base_height", or WRITE_YOUR_OWN */
  name: string;
  /** What the list shows for it */
  short: string;
  /** The heading it's listed under while browsing, like its module */
  group: string;
  about: string;
  tags: string[];
  /** Everything typing is matched against: its name, group, tags and whole docstring */
  text: string;
  /** Set apart at the end of the list, like writing your own */
  extra?: boolean;
}

interface PickerProps {
  choices: Choice[];
  /** The one picked now, if any */
  value?: string;
  /** What it says while nothing is picked, like "+ Add a reward…" */
  placeholder: string;
  onPick: (name: string) => void;
  className?: string;
  /** What the search field says before anything's typed */
  searchHint?: string;
  /**
   * Place the list against the window rather than the picker, for a picker in something
   * that scrolls and would cut it off, like the outline. It opens upward when there's no
   * room below.
   */
  floating?: boolean;
}

// Room the list needs below a floating picker to open downward
const FLOATING_ROOM_PX = 380;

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
  const [active, setActive] = useState(0);
  const [tag, setTag] = useState<string | null>(null);
  const root = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLUListElement>(null);

  // The tags these choices have, the most used first, to browse by
  const tags = useMemo(() => {
    const counts = new Map<string, number>();
    choices.forEach((c) =>
      c.tags.forEach((t) => counts.set(t, (counts.get(t) ?? 0) + 1)),
    );
    return [...counts]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .map(([t]) => t);
  }, [choices]);

  // Every word typed has to appear somewhere; those found in the name come first
  const shown = useMemo(() => {
    const tagged = tag ? choices.filter((c) => c.tags.includes(tag)) : choices;
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    if (!words.length) return tagged;
    const inName = (c: Choice) =>
      words.every((w) => c.name.toLowerCase().includes(w));
    const found = tagged.filter((c) => words.every((w) => c.text.includes(w)));
    return [...found.filter(inName), ...found.filter((c) => !inName(c))];
  }, [choices, query, tag]);

  useEffect(() => setActive(0), [query, tag]);
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) =>
      root.current && !root.current.contains(e.target as Node) && close();
    document.addEventListener("pointerdown", away);
    return () => document.removeEventListener("pointerdown", away);
  }, [open]);
  useEffect(() => {
    list.current
      ?.querySelector(".active")
      ?.scrollIntoView({ block: "nearest" });
  }, [active, open]);

  // Open with the current pick highlighted, so the arrow keys start from it
  const start = () => {
    const box = root.current?.getBoundingClientRect();
    if (floating && box) {
      const below = window.innerHeight - box.bottom >= FLOATING_ROOM_PX;
      setPlace({
        position: "fixed",
        left: box.left,
        ...(below
          ? { top: box.bottom + 4 }
          : { top: "auto", bottom: window.innerHeight - box.top + 4 }),
      });
    }
    setOpen(true);
    setActive(
      Math.max(
        0,
        choices.findIndex((c) => c.name === value),
      ),
    );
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
  const onKeyDown = (e: KeyboardEvent) => {
    // Stop keys here, so the page doesn't also act on Esc or the arrows
    e.stopPropagation();
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const step = e.key === "ArrowDown" ? 1 : -1;
      setActive((i) => (i + step + shown.length) % Math.max(shown.length, 1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      pick(shown[active]);
    } else if (e.key === "Escape") {
      e.preventDefault();
      close();
    } else if (e.key === "Tab") {
      close();
    }
  };

  const current = choices.find((c) => c.name === value);
  // While browsing, show a heading for each group if there's more than one. While typing, show
  // one ranked list.
  const headed =
    !query && new Set(shown.filter((c) => !c.extra).map((c) => c.group)).size > 1;
  return (
    <div className={`fn-picker ${className}`} ref={root}>
      {open ? (
        <input
          className="input fn-picker-search"
          autoFocus
          role="combobox"
          aria-expanded
          aria-controls="fn-picker-list"
          aria-activedescendant={
            shown[active] ? `fn-option-${active}` : undefined
          }
          placeholder={current ? current.short : searchHint}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onKeyDown}
          autoComplete="off"
        />
      ) : (
        <button
          className={`input fn-picker-button${current ? " mono" : ""}`}
          onClick={start}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              e.stopPropagation();
              start();
            }
          }}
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
              onPointerDown={(e) => e.preventDefault()}
            >
              {tags.map((t) => (
                <button
                  key={t}
                  className={t === tag ? "on" : ""}
                  aria-pressed={t === tag}
                  onClick={() => setTag(t === tag ? null : t)}
                >
                  {t}
                </button>
              ))}
            </div>
          )}
          <ul
            className="fn-picker-list"
            id="fn-picker-list"
            role="listbox"
            ref={list}
          >
            {shown.length === 0 && (
              <li className="fn-picker-none">
                Nothing {tag ? `tagged ${tag} ` : ""}matches '{query}'.
              </li>
            )}
            {shown.map((c, i) => (
              <li key={c.name} role="presentation">
                {headed && !c.extra && c.group !== shown[i - 1]?.group && (
                  <div className="fn-picker-module">{c.group}</div>
                )}
                {/* The search field keeps the focus, and handles the keys for the option it's on */}
                {/* eslint-disable-next-line jsx-a11y/click-events-have-key-events, jsx-a11y/interactive-supports-focus */}
                <div
                  id={`fn-option-${i}`}
                  role="option"
                  aria-selected={c.name === value}
                  className={`fn-option${i === active ? " active" : ""}${c.name === value ? " current" : ""}${c.extra ? " write" : ""}`}
                  onPointerMove={() => setActive(i)}
                  onClick={() => pick(c)}
                >
                  <span className="fn-option-name">
                    <span>
                      {c.extra ? `✎ ${c.short}` : c.short}
                      {query && c.group && (
                        <span className="faint"> · {c.group}</span>
                      )}
                    </span>
                    {c.tags.length > 0 && (
                      <span className="fn-option-tags">
                        {c.tags.join(" · ")}
                      </span>
                    )}
                  </span>
                  {c.about && (
                    <span className="fn-option-about">{c.about}</span>
                  )}
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

interface FnPickerProps {
  category: string;
  /** The function picked now, if any */
  value?: string;
  /** What it says while nothing is picked, like "+ Add a reward…" */
  placeholder: string;
  onPick: (name: string) => void;
  className?: string;
}

/** Picking an MDP function of one category, or writing your own. */
export function FnPicker({ category, ...props }: FnPickerProps) {
  const { registry, code } = useContext(FormContext);
  const choices = useMemo(() => {
    const all: Choice[] = Object.entries(registry?.functions ?? {})
      .filter(([, f]) => !f.deprecated && fitsCategory(f.category, category))
      .map(([name, f]) => {
        const module = name.includes(".")
          ? name.slice(0, name.lastIndexOf("."))
          : "";
        const tags = f.tags ?? [];
        return {
          name,
          short: name.slice(module ? module.length + 1 : 0),
          group: module,
          about: aboutOf(f.doc),
          tags,
          text: `${name} ${tags.join(" ")} ${f.doc ?? ""}`.toLowerCase(),
        };
      });
    const kind = FUNCTION_KINDS[category];
    if (kind && code) {
      const label = `Write your own ${kind.noun}…`;
      all.push({
        name: WRITE_YOUR_OWN,
        short: label,
        group: "",
        about: "A new function in your own module, from a template",
        tags: [],
        text: label.toLowerCase(),
        extra: true,
      });
    }
    return all;
  }, [registry, code, category]);
  return <Picker choices={choices} {...props} />;
}
