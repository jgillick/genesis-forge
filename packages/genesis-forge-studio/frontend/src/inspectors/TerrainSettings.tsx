import { useState } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { Row } from "../forms/Row";
import { ValueField } from "../forms/ValueField";
import { InspectorSection } from "./InspectorSection";
import { ANY_OBJECT_SCHEMA } from "./sceneParams";
import { newCell } from "./terrain";
import { TerrainCellSettings } from "./TerrainCellSettings";
import { TerrainGrid } from "./TerrainGrid";

/** The kind of terrain, and for a grid, its cells and the settings of the selected cell. */
export function TerrainSettings() {
  const { spec, edit } = useBuilder();
  const { terrain } = spec.scene;
  const [[row, column], setSelectedCell] = useState<[number, number]>([0, 0]);

  return (
    <InspectorSection title="Terrain" doc="A flat plane, or a grid of subterrains laid out by TerrainLayout.">
      <Row label="type">
        <select
          className="input"
          aria-label="Terrain type"
          value={terrain.type}
          onChange={(event) =>
            edit((draft) => {
              draft.scene.terrain =
                event.target.value === "layout" ? { type: "layout", grid: [[newCell()]] } : { type: "plane" };
            })
          }
        >
          <option value="plane">plane</option>
          <option value="layout">layout</option>
        </select>
      </Row>
      {terrain.type === "layout" && (
        <>
          <TerrainGrid row={row} column={column} onSelect={setSelectedCell} />
          <TerrainCellSettings row={row} column={column} />
          <h4>TerrainLayout options</h4>
          <ValueField
            schema={ANY_OBJECT_SCHEMA}
            value={terrain.options ?? {}}
            onChange={(options) =>
              edit((draft) => {
                draft.scene.terrain.options = options as Record<string, unknown>;
              })
            }
            path="scene.terrain.options"
          />
        </>
      )}
    </InspectorSection>
  );
}
