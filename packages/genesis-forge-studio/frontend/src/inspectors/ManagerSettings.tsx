import { Fragment } from "react";
import type { ReactNode } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import { Problems } from "../forms/Problems";
import { RenameInput } from "../forms/RenameInput";
import { Row } from "../forms/Row";
import { itemGroupsOf } from "../pages/items";
import { getObservationGroup, removeUnfilledGroup } from "../parts/observationGroups";
import { filterKeys } from "../shared/json";
import { managerPath } from "../shared/managers";
import { managerIdProblem } from "../shared/names";
import { countManagerRefs, countRefs, renameRefs } from "../shared/refs";
import { layoutOfTerrain } from "./terrain";

interface ManagerSettingsProps {
  id: string;
  /** Params to leave out, besides the ones that hold the manager's items */
  hidden: string[];
  onRenamed: (id: string) => void;
  onRemoved: () => void;
  /** Shown under the settings */
  children?: ReactNode;
}

/** A manager's id and arguments, and a button to remove it. */
export function ManagerSettings({ id, hidden, onRenamed, onRemoved, children }: ManagerSettingsProps) {
  const { spec, registry, edit } = useBuilder();
  const index = spec.managers.findIndex((candidate) => candidate.id === id);
  const manager = spec.managers[index];
  if (!manager) return null;
  const info = registry?.managers[manager.class];
  const path = managerPath(index, manager.id);
  // Its items have rows of their own
  const leftOut = new Set([...itemGroupsOf(manager, registry).map((group) => group.param), ...hidden]);
  const params = filterKeys(info?.params ?? {}, (name) => !leftOut.has(name));
  const args = filterKeys(manager.args, (name) => !leftOut.has(name));
  const argsLeftOut = filterKeys(manager.args, (name) => leftOut.has(name));

  const otherManagers = spec.managers.filter((other) => other.id !== id);
  const references = countManagerRefs(otherManagers, id);

  const rename = (to: string) => {
    const takenIds = spec.managers.map((other) => other.id);
    const problem = managerIdProblem(to, takenIds);
    if (problem) return problem;
    edit((draft) => {
      draft.managers = renameRefs(draft.managers, id, to);
      draft.managers[index].id = to;
    });
    onRenamed(to);
    return null;
  };
  const remove = () => {
    const agreed =
      references === 0 ||
      confirm(
        `${references} argument${references > 1 ? "s" : ""} of other managers point to '${id}', and will be left pointing at nothing. Remove it anyway?`,
      );
    if (!agreed) return;
    edit((draft) => {
      draft.managers.splice(index, 1);
      const hasObservations = info?.type === "observation";
      if (hasObservations) removeUnfilledGroup(draft, registry, getObservationGroup(manager));
    });
    onRemoved();
  };

  return (
    <>
      <Row label="id" hint="What other managers' $refs call it">
        <RenameInput value={manager.id} onRename={rename} />
        {references > 0 && <Referrers id={id} references={references} />}
      </Row>
      {/* ParamsForm shows these problems. Show them here only when the class isn't in the catalog. */}
      {!info && <Problems path={path} />}
      {info && (
        <ParamsForm
          params={params}
          args={args}
          path={path}
          onChange={(changedArgs) =>
            edit((draft) => {
              draft.managers[index].args = { ...changedArgs, ...argsLeftOut };
              // Only a layout can be pointed to, so a plane becomes one
              const usesLayout = countRefs(changedArgs, "terrain_layout") > 0;
              if (usesLayout) draft.scene.terrain = layoutOfTerrain(draft.scene);
            })
          }
        />
      )}
      {registry && !info && (
        <p className="bad">'{manager.class}' isn't a manager the catalog knows. Add its module under Your code.</p>
      )}
      {!registry && <p className="muted">Reading the catalog…</p>}
      {children}
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove {manager.id}
        </button>
      </div>
    </>
  );
}

interface ReferrersProps {
  id: string;
  /** How many arguments of other managers point to this manager */
  references: number;
}

/** How many references a manager has, and links to the managers that make them. */
function Referrers({ id, references }: ReferrersProps) {
  const { spec, select } = useBuilder();
  const referrers = spec.managers.filter((other) => other.id !== id && countRefs(other.args, id) > 0);
  return (
    <span className="muted small referrers">
      {references} reference{references > 1 ? "s" : ""}, from{" "}
      {referrers.map((referrer, position) => (
        <Fragment key={referrer.id}>
          {position > 0 && ", "}
          <button className="link-button" onClick={() => select({ kind: "manager", id: referrer.id })}>
            {referrer.id}
          </button>
        </Fragment>
      ))}
    </span>
  );
}
