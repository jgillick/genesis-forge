import { useContext } from "react";
import { FormContext } from "./formContext";

/**
 * The links of a URDF to keep separate, like an IMU's mount, instead of merging them into their
 * parents. These are exact names, not patterns. The list has the links on fixed joints and the
 * ones already kept, sorted by name so that ticking a link doesn't move it.
 */
export function KeptLinksField({ value, onChange }: { value: unknown; onChange: (value: unknown) => void }) {
  const { names } = useContext(FormContext);
  const kept = Array.isArray(value) ? value.filter((item) => typeof item === "string") : [];
  const merged = names?.merged ?? [];
  const choices = [...new Set([...kept, ...merged])].sort();
  if (!choices.length) {
    return (
      <p className="muted small">
        {names ? "None of its links are merged into others." : "The robot hasn't loaded yet."}
      </p>
    );
  }

  const setKept = (link: string, keep: boolean) =>
    onChange(keep ? [...kept, link] : kept.filter((other) => other !== link));

  return (
    <div className="kept-links">
      {choices.map((link) => (
        <label key={link} className="toggle">
          <input
            type="checkbox"
            checked={kept.includes(link)}
            onChange={(event) => setKept(link, event.target.checked)}
          />
          <span className="mono">{link}</span>
        </label>
      ))}
    </div>
  );
}
