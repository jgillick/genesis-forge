// Picking the robot: one of Genesis's own, one in the workspace, or any file on this computer
import { useEffect, useState } from "react";
import { api, errorMessage, Folder, RobotChoice, SpecData } from "./api";
import { NO_AUTOFILL } from "./inputs";

type Robot = SpecData["scene"]["robot"];

interface RobotPickerProps {
  experimentId: string;
  robot: Robot;
  onPick: (robot: Robot) => void;
}

const BROWSE = "__browse__";

export function RobotPicker({ experimentId, robot, onPick }: RobotPickerProps) {
  const [choices, setChoices] = useState<{ built_in: RobotChoice[]; workspace: RobotChoice[] } | null>(null);
  const [browsing, setBrowsing] = useState(false);

  useEffect(() => {
    api.robots(experimentId).then(setChoices, () => setChoices({ built_in: [], workspace: [] }));
  }, [experimentId]);

  const pick = (choice: { file: string; morph: string; fixed?: boolean }) => {
    // Other options stay, except whether it's bolted down, which goes with the robot (and
    // which Genesis refuses for an MJCF)
    const { fixed: _, ...options } = robot.options ?? {};
    onPick({
      ...robot,
      file: choice.file,
      morph: choice.morph,
      options: choice.fixed ? { ...options, fixed: true } : options,
    });
  };

  const all = [...(choices?.built_in ?? []), ...(choices?.workspace ?? [])];
  const known = all.some((c) => c.file === robot.file);

  return (
    <div className="robot-picker">
      <select
        className="input"
        aria-label="Robot model"
        value={robot.file}
        onChange={(e) => {
          if (e.target.value === BROWSE) setBrowsing(true);
          else pick(all.find((c) => c.file === e.target.value)!);
        }}
      >
        {!known && <option value={robot.file}>{robot.file}</option>}
        {choices === null && <option disabled>Looking for robots…</option>}
        {!!choices?.built_in.length && (
          <optgroup label="Built into Genesis">
            {choices.built_in.map((c) => (
              <option key={c.file} value={c.file}>
                {c.label} · {c.kind}
              </option>
            ))}
          </optgroup>
        )}
        {!!choices?.workspace.length && (
          <optgroup label="In this workspace">
            {choices.workspace.map((c) => (
              <option key={c.file} value={c.file}>
                {c.label} · {c.where}
              </option>
            ))}
          </optgroup>
        )}
        <option value={BROWSE}>Choose a file on this computer…</option>
      </select>
      <button className="button secondary" title="Choose a URDF or MJCF file on this computer" onClick={() => setBrowsing(true)}>
        Browse…
      </button>
      {browsing && (
        <FileBrowser
          experimentId={experimentId}
          onPick={(file) => {
            setBrowsing(false);
            pick(file);
          }}
          onClose={() => setBrowsing(false)}
        />
      )}
    </div>
  );
}

/** Folders on this computer, to find a URDF or MJCF file in. Starts at the spec's folder. */
function FileBrowser({
  experimentId,
  onPick,
  onClose,
}: {
  experimentId: string;
  onPick: (file: { file: string; morph: string }) => void;
  onClose: () => void;
}) {
  const [folder, setFolder] = useState<Folder | null>(null);
  const [typed, setTyped] = useState("");
  const [error, setError] = useState<string | null>(null);

  const open = (path?: string) =>
    api.folder(experimentId, path).then(
      (f) => {
        setFolder(f);
        setTyped(f.path);
        setError(null);
      },
      (e) => setError(errorMessage(e)),
    );

  useEffect(() => {
    open();
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      // So the builder doesn't also close its inspector
      e.preventDefault();
      onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const join = (name: string) => `${folder!.path.replace(/\/$/, "")}/${name}`;

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal file-browser" role="dialog" aria-label="Choose a robot file">
        <header className="modal-head">
          <h3>Choose a robot file</h3>
          <button className="icon-button" aria-label="Close" onClick={onClose}>
            ×
          </button>
        </header>
        <form
          className="file-path"
          onSubmit={(e) => {
            e.preventDefault();
            open(typed);
          }}
        >
          <button type="button" className="button secondary" disabled={!folder?.parent} onClick={() => open(folder!.parent!)}>
            ↑ Up
          </button>
          <input className="input mono" value={typed} onChange={(e) => setTyped(e.target.value)} aria-label="Folder" {...NO_AUTOFILL} />
          <button type="button" className="button secondary" onClick={() => open(folder?.home)}>
            Home
          </button>
        </form>
        {error && <p className="bad small">{error}</p>}
        <ul className="file-list">
          {folder?.folders.map((name) => (
            <li key={name}>
              <button onClick={() => open(join(name))}>
                <span aria-hidden>📁</span> {name}
              </button>
            </li>
          ))}
          {folder?.robots.map((r) => (
            <li key={r.name}>
              <button className="robot-file" onClick={() => onPick(r)}>
                <span className="kind">{r.morph}</span> {r.name}
              </button>
            </li>
          ))}
          {folder && !folder.folders.length && !folder.robots.length && <li className="muted small">Nothing here.</li>}
        </ul>
        <p className="muted small">
          Only URDF and MJCF files show. The robot's meshes are found next to its file, so it's used where it is rather
          than copied.
        </p>
      </div>
    </div>
  );
}
