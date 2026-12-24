import { Fragment } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import { ValueField } from "../forms/ValueField";
import { InspectorSection } from "./InspectorSection";
import { ANY_OBJECT_SCHEMA, ENV_PARAMS, withDefaults } from "./sceneParams";

/** Genesis's own options, by the scene key that holds them, with the class each comes from. */
const GENESIS_OPTIONS = [
  {
    key: "sim",
    className: "SimOptions",
    title: "Simulator",
    doc: "How Genesis steps the world: substeps, gravity and the floor.",
  },
  {
    key: "rigid",
    className: "RigidOptions",
    title: "Rigid solver",
    doc: "How Genesis solves collisions, contacts and joint limits.",
  },
] as const;

/** The environment's timing, and Genesis's own options. */
export function SimulationSettings() {
  const { spec, registry, edit } = useBuilder();
  return (
    <InspectorSection
      title="Simulation"
      doc="The environment's timing, and Genesis's own simulator and rigid solver options."
    >
      <h4>Environment</h4>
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
      {GENESIS_OPTIONS.map(({ key, className, title, doc }) => {
        const options = registry?.options?.[key];
        const setOptions = (value: Record<string, unknown>) =>
          edit((draft) => {
            draft.scene[key] = value;
          });
        return (
          <Fragment key={key}>
            <h4 title={`gs.options.${className}`}>{title}</h4>
            <p className="doc">{doc}</p>
            {options ? (
              <ParamsForm
                params={options.params}
                args={spec.scene[key] ?? {}}
                path={`scene.${key}`}
                onChange={setOptions}
              />
            ) : (
              // Without a description of the options, edit them as keys and values
              <ValueField
                schema={ANY_OBJECT_SCHEMA}
                value={spec.scene[key] ?? {}}
                onChange={(value) => setOptions(value as Record<string, unknown>)}
                path={`scene.${key}`}
              />
            )}
          </Fragment>
        );
      })}
    </InspectorSection>
  );
}
