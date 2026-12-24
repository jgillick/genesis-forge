import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import { Problems } from "../forms/Problems";
import { RenameInput } from "../forms/RenameInput";
import { Row } from "../forms/Row";
import type { ObjectData, ObjectShape } from "../shared/api";
import { filterKeys, renameKey } from "../shared/json";
import { nameProblem } from "../shared/names";
import { countManagerRefs, renameRefs } from "../shared/refs";
import { objectsLabel } from "../shared/words";
import { ObjectColors } from "./ObjectColors";
import { paramsFor } from "./objectParams";

/** The settings of a group of objects in the scene, like obstacles: shape, count, start position and colors. */
export function ObjectInspector({ name }: { name: string }) {
  const { spec, registry, edit, select } = useBuilder();
  const objects = spec.scene.objects?.[name];
  if (!objects) return <p className="muted inspector-empty">There's no object '{name}' any more.</p>;

  const path = `scene.objects.${name}`;
  const refId = `objects.${name}`;
  const { colors = [], ...settings } = objects;

  const editObjects = (change: (draft: ObjectData) => void) =>
    edit((specDraft) => {
      const draft = specDraft.scene.objects?.[name];
      if (draft) change(draft);
    });

  const setColors = (newColors: number[][]) =>
    editObjects((draft) => {
      if (newColors.length) draft.colors = newColors;
      else delete draft.colors;
    });

  const setSettings = (args: Record<string, unknown>) =>
    editObjects((draft) => {
      const shape = (args.shape ?? objects.shape) as ObjectShape;
      // After a change of shape, drop the old shape's sizes. The server refuses sizes the new shape doesn't take.
      const shapeParams = paramsFor(shape, registry);
      const kept = filterKeys(args, (key) => key in shapeParams);
      // Clear every setting first, so the ones left out of `args` are unset
      for (const key of Object.keys(draft)) delete draft[key as keyof ObjectData];
      Object.assign(draft, kept, colors.length ? { colors } : {});
    });

  const rename = (newName: string) => {
    const problem = nameProblem(newName, Object.keys(spec.scene.objects ?? {}));
    if (problem) return problem;
    edit((draft) => {
      draft.scene.objects = renameKey(draft.scene.objects ?? {}, name, newName);
      draft.managers = renameRefs(draft.managers, refId, `objects.${newName}`);
    });
    select({ kind: "object", name: newName });
    return null;
  };

  const remove = () => {
    const refCount = countManagerRefs(spec.managers, refId);
    const question = `${refCount} argument${refCount > 1 ? "s" : ""} point to these objects. Remove them anyway?`;
    const isConfirmed = refCount === 0 || confirm(question);
    if (!isConfirmed) return;
    edit((draft) => {
      delete draft.scene.objects?.[name];
    });
    select(null);
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">objects</span>
        <h2>{name}</h2>
        <p className="doc">
          {objectsLabel(objects)} in the scene. Managers take them as <span className="mono">{refId}</span>: a list of
          them, or the one object of a group of one. Give an event this group as its entity, like a reset that scatters
          them, and it runs once for each.
        </p>
      </header>
      <Problems path={path} />
      <Row label="name" hint={`Managers refer to it as ${refId}`}>
        <RenameInput value={name} onRename={rename} />
      </Row>
      <ParamsForm params={paramsFor(objects.shape, registry)} args={settings} path={path} onChange={setSettings} />
      <h4>Colors</h4>
      <p className="doc">Given to the objects in turn. With none, they're Genesis's own gray.</p>
      <ObjectColors colors={colors} onChange={setColors} />
      <Problems path={`${path}.colors`} />
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove {name}
        </button>
      </div>
    </div>
  );
}
