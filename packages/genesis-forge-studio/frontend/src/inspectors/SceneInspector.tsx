import type { ScenePart } from "../builder/selection";
import { CameraSettings } from "./CameraSettings";
import { ConfigSettings } from "./ConfigSettings";
import { EnvSettings } from "./EnvSettings";
import { RobotSettings } from "./RobotSettings";
import { RunnerSettings } from "./RunnerSettings";
import { SimulationSettings } from "./SimulationSettings";
import { TerrainSettings } from "./TerrainSettings";
import { TrainingSettings } from "./TrainingSettings";
import { YourCode } from "./YourCode";

/** The settings of one part of the scene. */
export function SceneInspector({ part }: { part: ScenePart }) {
  switch (part) {
    case "robot":
      return <RobotSettings />;
    case "terrain":
      return <TerrainSettings />;
    case "camera":
      return <CameraSettings />;
    case "env":
      return <EnvSettings />;
    case "simulation":
      return <SimulationSettings />;
    case "training":
      return <TrainingSettings />;
    case "network":
      return (
        <ConfigSettings
          doc="The policy is the actor. The critic only helps while training: it guesses how well things are going."
          sections={[
            { key: "actor", title: "Actor" },
            { key: "critic", title: "Critic" },
          ]}
        />
      );
    case "algorithm":
      return (
        <ConfigSettings
          doc="How rsl_rl changes the policy after each round of practice."
          sections={[{ key: "algorithm" }]}
        />
      );
    case "runner":
      return <RunnerSettings />;
    case "imports":
      return <YourCode />;
  }
}
