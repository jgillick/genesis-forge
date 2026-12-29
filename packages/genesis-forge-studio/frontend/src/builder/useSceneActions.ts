// Adding sensors, objects and managers to the spec, and moving sensors
import { useCallback } from "react";
import type { ObjectShape, Registry, SpecData } from "../shared/api";
import { uniqueName } from "../shared/names";
import { layoutOfTerrain } from "../inspectors/terrain";
import { newManager, newSensor, OBJECT_GROUP_NAMES } from "./newParts";
import type { Mount, Selection } from "./selection";
import type { SpecEdit } from "./useSpecHistory";

/** Each add function also opens what it added. */
export function useSceneActions(
  spec: SpecData | null,
  registry: Registry | null,
  edit: SpecEdit,
  select: (selection: Selection) => void,
) {
  const addSensor = useCallback(
    (mount: Mount, type: string) => {
      const name = uniqueName(type.toLowerCase(), Object.keys(spec?.scene.sensors ?? {}));
      const sensor = newSensor(type, mount, registry);
      edit((draft) => {
        draft.scene.sensors = { ...(draft.scene.sensors ?? {}), [name]: sensor };
      });
      select({ kind: "sensor", name });
    },
    [spec, registry, edit, select],
  );

  const moveSensor = (name: string, pos: number[], euler: number[]) =>
    edit((draft) => {
      const sensor = draft.scene.sensors?.[name];
      if (!sensor) return;
      sensor.pos_offset = pos;
      sensor.euler_offset = euler;
    });

  const addObjects = (shape: ObjectShape) => {
    const name = uniqueName(OBJECT_GROUP_NAMES[shape], Object.keys(spec?.scene.objects ?? {}));
    edit((draft) => {
      draft.scene.objects = { ...(draft.scene.objects ?? {}), [name]: { shape } };
    });
    select({ kind: "object", name });
  };

  const addManager = useCallback(
    (className: string) => {
      if (!spec) return;
      const manager = newManager(className, spec, registry);
      const isForTerrain = registry?.managers[className]?.type === "terrain";
      edit((draft) => {
        // A new terrain manager points to the terrain's layout, which a plane doesn't have
        if (isForTerrain) draft.scene.terrain = layoutOfTerrain(draft.scene);
        draft.managers.push(manager);
      });
      // A terrain manager's settings are on the terrain's page
      select(isForTerrain ? { kind: "scene", part: "terrain" } : { kind: "manager", id: manager.id });
    },
    [spec, registry, edit, select],
  );

  return { addSensor, moveSensor, addObjects, addManager };
}

export type SceneActions = Omit<ReturnType<typeof useSceneActions>, "addSensor" | "addManager">;
