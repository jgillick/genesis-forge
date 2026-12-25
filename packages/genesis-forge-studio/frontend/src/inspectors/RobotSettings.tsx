import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import { ValueField } from "../forms/ValueField";
import { InspectorSection } from "./InspectorSection";
import { RobotPicker } from "./RobotPicker";
import { ANY_OBJECT_SCHEMA, ROBOT_PARAMS, withDefaults } from "./sceneParams";

/** Which robot the scene has, where it stands, and how Genesis loads its file. */
export function RobotSettings() {
  const { spec, registry, edit, posing } = useBuilder();
  // RobotPicker sets the file and morph, and the options have a form of their own. Leave them
  // out of the placement form, which would list them as settings it doesn't know.
  const { file, morph, options = {}, ...placement } = spec.scene.robot;
  const morphInfo = registry?.morphs?.[morph];
  const setOptions = (value: unknown) =>
    edit((draft) => {
      draft.scene.robot.options = value as Record<string, unknown>;
    });
  return (
    <InspectorSection title="Robot" doc="One of Genesis's own robots, or your own URDF or MJCF file.">
      <RobotPicker
        onPick={(robot) => {
          // The height of the last robot is rarely right for a new one
          if (robot.file !== file) posing.placeOnGround();
          edit((draft) => {
            draft.scene.robot = robot;
          });
        }}
      />
      <ParamsForm
        params={withDefaults(ROBOT_PARAMS, registry?.defaults.robot)}
        args={placement}
        path="scene.robot"
        onChange={(args) =>
          edit((draft) => {
            draft.scene.robot = { file, morph, options, ...args };
          })
        }
      />
      <p className="doc">
        A robot you pick is placed on the ground, posed in its default_pos. Pose its joints, and place it on the ground
        again, from Pose at the bottom left of the 3D view.
      </p>
      <h4 title={`gs.morphs.${morph}`}>{morph} options</h4>
      <p className="doc">
        How Genesis loads the file: its collision shapes, which links it merges, and the joints' armature.
      </p>
      {morphInfo ? (
        <ParamsForm params={morphInfo.params} args={options} path="scene.robot.options" onChange={setOptions} />
      ) : (
        // Without a description of the options, edit them as keys and values
        <ValueField schema={ANY_OBJECT_SCHEMA} value={options} onChange={setOptions} path="scene.robot.options" />
      )}
    </InspectorSection>
  );
}
