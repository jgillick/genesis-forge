// Picking an MDP function by typing: there are dozens of rewards alone, and a name like
// "flat_orientation_l2" is found as easily by "tilt" or "level", which are in what it does.
// Or by browsing one tag, like "posture", which its docstring ends with.
import {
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

interface Choice {
  /** Its registry name, like "rewards.base_height", or WRITE_YOUR_OWN */
  name: string;
  short: string;
  module: string;
  about: string;
  tags: string[];
  /** Everything typing is matched against: its name, module, tags and whole docstring */
  text: string;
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

export function FnPicker({
  category,
  value,
  placeholder,
  onPick,
  className = "",
}: FnPickerProps) {
  const { registry, code } = useContext(FormContext);
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const [tag, setTag] = useState<string | null>(null);
  const root = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLUListElement>(null);

  const choices = useMemo(() => {
    const all: Choice[] = Object.entries(registry?.functions ?? {})
      .filter(([, f]) => fitsCategory(f.category, category))
      .map(([name, f]) => {
        const module = name.includes(".")
          ? name.slice(0, name.lastIndexOf("."))
          : "";
        const short = name.slice(module ? module.length + 1 : 0);
        const tags = f.tags ?? [];
        return {
          name,
          short,
          module,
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
        module: "",
        about: "A new function in your own module, from a template",
        tags: [],
        text: label.toLowerCase(),
      });
    }
    return all;
  }, [registry, code, category]);

  // The tags these functions have, the most used first, to browse by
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

  // Opened on the one picked now, so the arrows move from it
  const start = () => {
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
    // Kept from the page's own keys, like Esc leaving the item or arrows moving between rows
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
  // Headed by module while browsing, when there's more than one; typing ranks them instead
  const headed =
    !query &&
    new Set(shown.filter((c) => c.name !== WRITE_YOUR_OWN).map((c) => c.module))
      .size > 1;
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
          placeholder={
            current
              ? current.short
              : "Type to find one, by name or by what it does"
          }
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onKeyDown}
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
        <div className="fn-picker-pop">
          {tags.length > 1 && (
            // Pressed without taking the focus from the search, so typing carries on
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
                {headed &&
                  c.name !== WRITE_YOUR_OWN &&
                  c.module !== shown[i - 1]?.module && (
                    <div className="fn-picker-module">{c.module}</div>
                  )}
                <div
                  id={`fn-option-${i}`}
                  role="option"
                  aria-selected={c.name === value}
                  className={`fn-option${i === active ? " active" : ""}${c.name === value ? " current" : ""}${c.name === WRITE_YOUR_OWN ? " write" : ""}`}
                  onPointerMove={() => setActive(i)}
                  onClick={() => pick(c)}
                >
                  <span className="fn-option-name">
                    <span>
                      {c.name === WRITE_YOUR_OWN ? `✎ ${c.short}` : c.short}
                      {query && c.module && (
                        <span className="faint"> · {c.module}</span>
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
