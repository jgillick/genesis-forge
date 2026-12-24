import type { ScenePart } from "../builder/selection";
import { CameraSettings } from "./CameraSettings";
import { RobotSettings } from "./RobotSettings";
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
    case "simulation":
      return <SimulationSettings />;
    case "training":
      return <TrainingSettings />;
    case "imports":
      return <YourCode />;
  }
}
