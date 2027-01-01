import { Fragment } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import { isPlainObject } from "../shared/json";
import { configParams } from "./configParams";
import { InspectorSection } from "./InspectorSection";

/** One part of the training library's config, by its key in it. */
interface ConfigSection {
  key: string;
  /** Left out when there's only one */
  title?: string;
}

interface ConfigSettingsProps {
  doc: string;
  sections: ConfigSection[];
}

/** Parts of the training library's config as forms, with the settings the spec already has in them. */
export function ConfigSettings({ doc, sections }: ConfigSettingsProps) {
  const { spec, edit } = useBuilder();
  const cfg = isPlainObject(spec.training?.cfg) ? spec.training.cfg : {};
  return (
    <InspectorSection doc={doc}>
      {sections.map(({ key, title }) => {
        const config = isPlainObject(cfg[key]) ? cfg[key] : null;
        if (!config) return null;
        return (
          <Fragment key={key}>
            {title && <h4>{title}</h4>}
            <ParamsForm
              params={configParams(config)}
              args={config}
              path={`training.cfg.${key}`}
              // Taking a setting out would take its row away too, because the rows come from the config
              canUnset={false}
              onChange={(changed) =>
                edit((draft) => {
                  draft.training = { ...draft.training, cfg: { ...cfg, [key]: changed } };
                })
              }
            />
          </Fragment>
        );
      })}
    </InspectorSection>
  );
}
