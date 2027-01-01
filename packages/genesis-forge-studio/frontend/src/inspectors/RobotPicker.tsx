import { ChangeEvent, useState } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { api, errorMessage } from "../shared/api";
import type { SpecData } from "../shared/api";
import { FileBrowser } from "./FileBrowser";
import type { RobotFile } from "./FileBrowser";
import { fileName } from "../shared/words";
import { NO_CHOICES, useRobotChoices } from "./useRobotChoices";

type Robot = SpecData["scene"]["robot"];

/** The menu option that opens the file browser */
const BROWSE = "__browse__";

/**
 * Starts the option values of the studio's own robots, before the robot's id. They have no file
 * in the workspace until you pick one.
 */
const BUNDLED = "bundled:";

/** Picks the robot: one that comes with Genesis or the studio, one in the workspace, or any file on this computer. */
export function RobotPicker({ onPick }: { onPick: (robot: Robot) => void }) {
  const { experimentId, spec } = useBuilder();
  const { robot } = spec.scene;
  const { choices, reload } = useRobotChoices(experimentId);
  const [browsing, setBrowsing] = useState(false);
  const [adding, setAdding] = useState(false);
  const [error, setError] = useState<string | null>(null);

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
      await reload();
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
      <select
        className="input"
        aria-label="Robot model"
        title={robot.file}
        value={robot.file}
        disabled={adding}
        onChange={onSelect}
      >
        {!isListed && <option value={robot.file}>{fileName(robot.file)}</option>}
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
