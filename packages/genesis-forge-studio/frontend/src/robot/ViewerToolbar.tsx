import { useBuilder } from "../builder/BuilderContext";
import { AddSensorButtons } from "./AddSensorButtons";
import type { GizmoMode } from "./gizmo";
import type { ViewSettings } from "./useViewSettings";
import { canDrag, viewSelection } from "./viewSelection";

/** The buttons over the 3D view: what you can do with the selected part, and how the robot is shown. */
export function ViewerToolbar({ settings }: { settings: ViewSettings }) {
  const { spec, preview, selection, select, addSensor } = useBuilder();
  const { mode, setMode, hidden, toggleHidden, showAll, xray, setXray } = settings;
  const { link, site, sensor } = viewSelection(selection, preview);

  return (
    <div className="viewer-toolbar">
      {canDrag(sensor, spec.scene.sensors) && <GizmoModeToggle mode={mode} onChange={setMode} />}
      {link && (
        <AddSensorButtons name={link} label={`Add a sensor to ${link}`} onAdd={(type) => addSensor({ link }, type)} />
      )}
      {site && !site.problem && (
        <AddSensorButtons
          name={site.name}
          label={`Add a sensor to the site ${site.name}`}
          onAdd={(type) => addSensor({ site: site.name }, type)}
        />
      )}
      {link && (
        <div className="segmented">
          <button
            title="Hide this link to get at what's under it"
            onClick={() => {
              toggleHidden(link);
              select(null);
            }}
          >
            Hide
          </button>
        </div>
      )}
      {!selection && preview && (
        <span className="viewer-hint">
          Click a link{preview.sites.length > 0 && " or a site"} to add a sensor to it
        </span>
      )}
      {preview && (
        <div className="segmented viewer-view" role="group" aria-label="View">
          {hidden.size > 0 && <button onClick={showAll}>Show {hidden.size} hidden</button>}
          <button
            className={xray ? "on" : ""}
            aria-pressed={xray}
            title="See through the robot. Pick links from the list while it's on."
            onClick={() => setXray(!xray)}
          >
            X-ray
          </button>
        </div>
      )}
    </div>
  );
}

interface GizmoModeToggleProps {
  mode: GizmoMode;
  onChange: (mode: GizmoMode) => void;
}

/** Picks whether dragging the selected sensor moves it or turns it. */
function GizmoModeToggle({ mode, onChange }: GizmoModeToggleProps) {
  return (
    <div className="segmented" role="group" aria-label="Gizmo">
      <button
        className={mode === "translate" ? "on" : ""}
        aria-pressed={mode === "translate"}
        onClick={() => onChange("translate")}
      >
        Move
      </button>
      <button
        className={mode === "rotate" ? "on" : ""}
        aria-pressed={mode === "rotate"}
        onClick={() => onChange("rotate")}
      >
        Rotate
      </button>
    </div>
  );
}
