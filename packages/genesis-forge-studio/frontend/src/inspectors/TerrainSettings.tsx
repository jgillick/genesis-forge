import { useContext, useState } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { FormContext } from "../forms/formContext";
import { ParamsForm } from "../forms/ParamsForm";
import { filterKeys, mapValues } from "../shared/json";
import { managerType } from "../shared/managers";
import { refTargets } from "../shared/refs";
import { InspectorSection } from "./InspectorSection";
import { ManagerSettings } from "./ManagerSettings";
import { keepCentered, layoutOfTerrain, paramsFromLayout, useEditLayout } from "./terrain";
import { TerrainCellSettings } from "./TerrainCellSettings";
import { TerrainGrid } from "./TerrainGrid";

/** The grid of subterrains, the selected one's settings, the layout's options and the terrain manager. */
export function TerrainSettings() {
  const { spec, registry, select, addManager } = useBuilder();
  const form = useContext(FormContext);
  const editLayout = useEditLayout();
  const terrain = layoutOfTerrain(spec.scene);
  const { options = {} } = terrain;
  // A plane is shown as a layout, so a manager's settings here can point to it like one
  const targets = refTargets({ ...spec, scene: { ...spec.scene, terrain } }, registry);
  const terrainManagers = spec.managers.filter((manager) => managerType(registry, manager) === "terrain");
  const [[row, column], setSelectedCell] = useState<[number, number]>([0, 0]);
  // A terrain manager can be what's selected. Once its id is gone, that selection shows nothing.
  const stayHere = () => select({ kind: "scene", part: "terrain" });

  return (
    <InspectorSection doc="The ground, as a grid of subterrains.">
      <TerrainGrid row={row} column={column} onSelect={setSelectedCell} />
      <TerrainCellSettings row={row} column={column} />

      <h4 title="genesis_forge.terrain.TerrainLayout">Layout options</h4>
      {registry?.terrain_layout && (
        <ParamsForm
          // JSON can't hold a surface, so only show one that's already in the spec
          params={filterKeys(registry.terrain_layout.params, (name) => name !== "surface" || name in options)}
          args={options}
          path="scene.terrain.options"
          onChange={(changed) =>
            editLayout((draftLayout) => {
              const defaults = mapValues(registry.terrain_layout?.params ?? {}, (param) => param.default);
              draftLayout.options = keepCentered(options, changed, defaults);
            })
          }
        />
      )}

      <h4>Terrain manager</h4>
      <p className="doc">Lets rewards, resets and the curriculum use the terrain, like its height under the robot.</p>
      <FormContext.Provider value={{ ...form, targets }}>
        {terrainManagers.map((manager) => (
          <ManagerSettings
            key={manager.id}
            id={manager.id}
            hidden={paramsFromLayout(manager, spec)}
            onRenamed={stayHere}
            onRemoved={stayHere}
          />
        ))}
      </FormContext.Provider>
      {registry && terrainManagers.length === 0 && (
        <div className="row-actions">
          <button className="add-button" onClick={() => addManager("TerrainManager")}>
            + Add a terrain manager
          </button>
        </div>
      )}
    </InspectorSection>
  );
}
