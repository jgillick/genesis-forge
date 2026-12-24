// Pick the robot: one that comes with Genesis or the studio, one in the workspace, or any file on this computer
import { ChangeEvent, FormEvent, useEffect, useState } from "react";
import { api, errorMessage, Folder, RobotChoices, SpecData } from "../shared/api";
import { Dialog } from "../shared/Dialog";
import { NO_AUTOFILL } from "../forms/inputs";
import { useLatestRequest } from "../shared/useLatestRequest";

type Robot = SpecData["scene"]["robot"];

/** A robot's model file, as the spec writes it */
interface RobotFile {
  file: string;
  morph: string;
  /** Bolted to the world, like an arm on a table */
  fixed?: boolean;
}

interface RobotPickerProps {
  experimentId: string;
  robot: Robot;
  onPick: (robot: Robot) => void;
}

/** The menu option that opens the file browser */
const BROWSE = "__browse__";
/**
 * Starts the option values of the studio's own robots, before the robot's id. They have no file
 * in the workspace until you pick one.
 */
const BUNDLED = "bundled:";
const NO_CHOICES: RobotChoices = { built_in: [], bundled: [], workspace: [] };

export function RobotPicker({ experimentId, robot, onPick }: RobotPickerProps) {
  // Null while the list loads
  const [choices, setChoices] = useState<RobotChoices | null>(null);
  const [browsing, setBrowsing] = useState(false);
  const [adding, setAdding] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const startLoading = useLatestRequest();
  const load = async () => {
    const isLatest = startLoading();
    const loaded = await api.robots(experimentId).catch(() => NO_CHOICES);
    const stillWanted = isLatest();
    if (stillWanted) setChoices(loaded);
  };
  useEffect(() => {
    load();
    // load is a new function on each render, and only depends on the experiment
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [experimentId]);

  const pick = (choice: RobotFile) => {
    // Keep the old robot's options except `fixed`. That one belongs to the robot, and Genesis
    // refuses it for an MJCF file.
    const { fixed: _, ...options } = robot.options ?? {};
    onPick({
      ...robot,
      file: choice.file,
      morph: choice.morph,
      options: choice.fixed ? { ...options, fixed: true } : options,
    });
  };

  const addBundled = async (robotId: string) => {
    setAdding(true);
    setError(null);
    try {
      const copy = await api.addBundledRobot(experimentId, robotId);
      pick(copy);
      // Reload the list, which now has the copy in the workspace
      await load();
    } catch (caught) {
      setError(errorMessage(caught));
    } finally {
      setAdding(false);
    }
  };

  const { built_in: builtIn, bundled, workspace } = choices ?? NO_CHOICES;
  const pickable = [...builtIn, ...workspace];
  const isListed = pickable.some((choice) => choice.file === robot.file);

  const onSelect = (event: ChangeEvent<HTMLSelectElement>) => {
    const selected = event.target.value;
    if (selected === BROWSE) {
      setBrowsing(true);
      return;
    }
    const isBundled = selected.startsWith(BUNDLED);
    if (isBundled) {
      addBundled(selected.slice(BUNDLED.length));
      return;
    }
    const picked = pickable.find((choice) => choice.file === selected);
    if (picked) pick(picked);
  };

  return (
    <div className="robot-picker">
      <select className="input" aria-label="Robot model" value={robot.file} disabled={adding} onChange={onSelect}>
        {!isListed && <option value={robot.file}>{robot.file}</option>}
        {choices === null && <option disabled>Looking for robots…</option>}
        {builtIn.length > 0 && (
          <optgroup label="Built into Genesis">
            {builtIn.map((choice) => (
              <option key={choice.file} value={choice.file}>
                {choice.label} · {choice.kind}
              </option>
            ))}
          </optgroup>
        )}
        {bundled.length > 0 && (
          <optgroup label="Comes with the studio">
            {bundled.map((choice) => (
              <option key={choice.id} value={BUNDLED + choice.id}>
                {choice.label} · {choice.kind}
              </option>
            ))}
          </optgroup>
        )}
        {workspace.length > 0 && (
          <optgroup label="In this workspace">
            {workspace.map((choice) => (
              <option key={choice.file} value={choice.file}>
                {choice.label} · {choice.where}
              </option>
            ))}
          </optgroup>
        )}
        <option value={BROWSE}>Choose a file on this computer…</option>
      </select>
      <button
        className="button secondary"
        title="Choose a URDF or MJCF file on this computer"
        onClick={() => setBrowsing(true)}
      >
        Browse…
      </button>
      {adding && <p className="muted small">Copying the robot into the workspace…</p>}
      {error && <p className="bad small">{error}</p>}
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

/** Browses the folders on this computer for a URDF or MJCF file. Starts at the spec's folder. */
function FileBrowser({
  experimentId,
  onPick,
  onClose,
}: {
  experimentId: string;
  onPick: (file: RobotFile) => void;
  onClose: () => void;
}) {
  const [folder, setFolder] = useState<Folder | null>(null);
  const [typedPath, setTypedPath] = useState("");
  const [error, setError] = useState<string | null>(null);

  const startRequest = useLatestRequest();

  /** Shows a folder. Without a path, the server picks the spec's folder. */
  const open = async (path?: string) => {
    const isLatest = startRequest();
    try {
      const opened = await api.folder(experimentId, path);
      const isStale = !isLatest();
      if (isStale) return;
      setFolder(opened);
      setTypedPath(opened.path);
      setError(null);
    } catch (caught) {
      const stillWanted = isLatest();
      if (stillWanted) setError(errorMessage(caught));
    }
  };

  useEffect(() => {
    open();
    // Only when the browser first shows. After that, it opens the folders you click.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    open(typedPath);
  };

  const parent = folder?.parent;
  const isEmpty = folder !== null && !folder.folders.length && !folder.robots.length;
  // Without its trailing slash, which only the root folder has
  const folderPath = folder?.path.replace(/\/$/, "");

  return (
    <Dialog label="Choose a robot file" className="file-browser" onClose={onClose} closeOnBackdrop>
      <header className="modal-head">
        <h3>Choose a robot file</h3>
        <button className="icon-button" aria-label="Close" onClick={onClose}>
          ×
        </button>
      </header>
      <form className="file-path" onSubmit={onSubmit}>
        <button
          type="button"
          className="button secondary"
          disabled={!parent}
          onClick={() => {
            if (parent) open(parent);
          }}
        >
          ↑ Up
        </button>
        <input
          className="input mono"
          value={typedPath}
          onChange={(event) => setTypedPath(event.target.value)}
          aria-label="Folder"
          {...NO_AUTOFILL}
        />
        <button type="button" className="button secondary" onClick={() => open(folder?.home)}>
          Home
        </button>
      </form>
      {error && <p className="bad small">{error}</p>}
      <ul className="file-list">
        {folder?.folders.map((name) => (
          <li key={name}>
            <button onClick={() => open(`${folderPath}/${name}`)}>
              <span aria-hidden>📁</span> {name}
            </button>
          </li>
        ))}
        {folder?.robots.map((robot) => (
          <li key={robot.name}>
            <button className="robot-file" onClick={() => onPick(robot)}>
              <span className="kind">{robot.morph}</span> {robot.name}
            </button>
          </li>
        ))}
        {isEmpty && <li className="muted small">Nothing here.</li>}
      </ul>
      <p className="muted small">
        Only URDF and MJCF files show. The robot's meshes are found next to its file, so it's used where it is rather
        than copied.
      </p>
    </Dialog>
  );
}
