import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import type { CameraPlacement } from "../robot/view";
import { InspectorSection } from "./InspectorSection";
import { CAMERA_PARAMS, withDefaults } from "./sceneParams";

// Decimal places a camera placed from the 3D view keeps, in metres
const CAMERA_PLACES = 3;
const roundPlacement = (position: number[]) => position.map((metres) => Number(metres.toFixed(CAMERA_PLACES)));

/** The camera that records the training videos. */
export function CameraSettings() {
  const { spec, registry, edit, view } = useBuilder();
  const { camera } = spec.scene;
  const recordsVideos = camera !== null;
  const lookThrough = () => {
    const placement = { ...registry?.defaults.camera, ...camera } as unknown as CameraPlacement;
    view.current?.lookThrough(placement);
  };
  const takeCurrentView = () => {
    const current = view.current?.current();
    if (!current) return;
    const placement = { pos: roundPlacement(current.pos), lookat: roundPlacement(current.lookat) };
    edit((draft) => {
      draft.scene.camera = { ...draft.scene.camera, ...placement };
    });
  };
  return (
    <InspectorSection title="Camera" doc="Records the training videos. With it off, no videos are recorded.">
      <label className="toggle">
        <input
          type="checkbox"
          checked={recordsVideos}
          onChange={(event) =>
            edit((draft) => {
              draft.scene.camera = event.target.checked ? {} : null;
            })
          }
        />
        Record videos
      </label>
      {recordsVideos && (
        <div className="row-actions">
          <button
            className="button secondary"
            title="Move the 3D view to where this camera is, framing what it records"
            // The catalog has the defaults for the settings the camera leaves out
            disabled={!registry}
            onClick={lookThrough}
          >
            Look through it
          </button>
          <button
            className="button secondary"
            title="Put the camera where the 3D view is, looking at what it looks at"
            onClick={takeCurrentView}
          >
            Use current view
          </button>
        </div>
      )}
      {recordsVideos && (
        <ParamsForm
          params={withDefaults(CAMERA_PARAMS, registry?.defaults.camera)}
          args={camera ?? {}}
          path="scene.camera"
          onChange={(settings) =>
            edit((draft) => {
              draft.scene.camera = settings;
            })
          }
        />
      )}
    </InspectorSection>
  );
}
