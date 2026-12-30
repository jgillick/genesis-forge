import { useEffect, useState } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { errorMessage } from "../shared/api";
import { InspectorSection } from "./InspectorSection";

/** The runner's own config as JSON, for the settings that have no form. */
export function RunnerSettings() {
  const { spec, edit } = useBuilder();
  const cfg = spec.training?.cfg;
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
    <InspectorSection doc="The full config for RSL-RL's OnPolicyRunner, including the networks and algorithm above.">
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
