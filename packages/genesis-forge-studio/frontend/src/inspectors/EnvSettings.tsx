import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import { InspectorSection } from "./InspectorSection";
import { ENV_PARAMS, withDefaults } from "./sceneParams";

/** The environment's timing. */
export function EnvSettings() {
  const { spec, registry, edit } = useBuilder();
  return (
    <InspectorSection doc="How long each episode lasts, and the time step, which is how long the policy waits between moves.">
      <ParamsForm
        params={withDefaults(ENV_PARAMS, registry?.defaults.env)}
        args={spec.env ?? {}}
        path="env"
        onChange={(env) =>
          edit((draft) => {
            draft.env = env;
          })
        }
      />
    </InspectorSection>
  );
}
