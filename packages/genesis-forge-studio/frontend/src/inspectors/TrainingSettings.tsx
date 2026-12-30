import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import { isPlainObject } from "../shared/json";
import { InspectorSection } from "./InspectorSection";
import { TRAINING_PARAMS, withDefaults } from "./sceneParams";
import { wandbProject, withWandbProject } from "./wandbConfig";

/** How much a spec trains, and how often it records a video. */
export function TrainingSettings() {
  const { spec, registry, edit } = useBuilder();
  // There is only one runner, so the form has no field for it
  const { cfg, runner, ...settings } = spec.training ?? {};
  const runnerConfig = isPlainObject(cfg) ? cfg : {};
  const project = wandbProject(runnerConfig);
  return (
    <InspectorSection doc="The studio trains your policy with the RSL-RL library. You can change the number of environments and iterations for a single run from the Train button.">
      <ParamsForm
        params={withDefaults(TRAINING_PARAMS, registry?.defaults.training)}
        args={project === undefined ? settings : { ...settings, wandb_project: project }}
        path="training"
        onChange={({ wandb_project: nextProject, ...nextSettings }) =>
          edit((draft) => {
            const next = runner === undefined ? nextSettings : { runner, ...nextSettings };
            const nextConfig = withWandbProject(runnerConfig, nextProject as string | undefined);
            const hasConfig = cfg !== undefined || Object.keys(nextConfig).length > 0;
            draft.training = hasConfig ? { ...next, cfg: nextConfig } : next;
          })
        }
      />
    </InspectorSection>
  );
}
