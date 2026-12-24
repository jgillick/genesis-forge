import { useEffect, useState } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import { errorMessage } from "../shared/api";
import { InspectorSection } from "./InspectorSection";
import { TRAINING_PARAMS, withDefaults } from "./sceneParams";

/** How a spec trains: the runner's settings, and the runner's own config as JSON. */
export function TrainingSettings() {
  const { spec, registry, edit } = useBuilder();
  const { cfg, ...settings } = spec.training ?? {};
  const savedConfig = JSON.stringify(cfg ?? {}, null, 2);
  const [configText, setConfigText] = useState(savedConfig);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => setConfigText(savedConfig), [savedConfig]);

  const saveConfig = () => {
    // Without a change there's nothing to save, and no step to undo
    if (configText === savedConfig) {
      setError(null);
      return;
    }
    try {
      const parsed = JSON.parse(configText);
      setError(null);
      edit((draft) => {
        draft.training = { ...(draft.training ?? {}), cfg: parsed };
      });
    } catch (caught) {
      setError(errorMessage(caught));
    }
  };

  return (
    <InspectorSection
      title="Training"
      doc="How the studio trains it, with rsl_rl's OnPolicyRunner. The launch form can change the number of environments and iterations for one run."
    >
      <ParamsForm
        params={withDefaults(TRAINING_PARAMS, registry?.defaults.training)}
        args={settings}
        path="training"
        onChange={(next) =>
          edit((draft) => {
            draft.training = cfg === undefined ? next : { ...next, cfg };
          })
        }
      />
      <h4>Runner config</h4>
      <textarea
        className="input mono cfg"
        aria-label="Runner config"
        spellCheck={false}
        value={configText}
        onChange={(event) => setConfigText(event.target.value)}
        onBlur={saveConfig}
      />
      {error && <p className="bad small">Not saved, it isn't JSON: {error}</p>}
    </InspectorSection>
  );
}
