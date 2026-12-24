import { Fragment } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { DocText } from "../forms/DocText";
import { ParamsForm } from "../forms/ParamsForm";
import { Problems } from "../forms/Problems";
import { RenameInput } from "../forms/RenameInput";
import { Row } from "../forms/Row";
import { itemGroupsOf } from "../pages/items";
import { filterKeys } from "../shared/json";
import { managerPath } from "../shared/managers";
import { managerIdProblem } from "../shared/names";
import { countManagerRefs, countRefs, renameRefs } from "../shared/refs";

interface ManagerInspectorProps {
  id: string;
  /** A param that the page in the middle already edits, if any */
  drawn?: string;
}

/** A manager's id and arguments. */
export function ManagerInspector({ id, drawn }: ManagerInspectorProps) {
  const { spec, registry, edit, select } = useBuilder();
  const index = spec.managers.findIndex((candidate) => candidate.id === id);
  const manager = spec.managers[index];
  if (!manager) return <p className="muted inspector-empty">There's no manager '{id}' any more.</p>;
  const info = registry?.managers[manager.class];
  const path = managerPath(index, manager.id);
  // The page in the middle edits the manager's items, and the `drawn` param. Leave those out here.
  const onPage = new Set(itemGroupsOf(manager, registry).map((group) => group.param));
  if (drawn) onPage.add(drawn);
  const params = filterKeys(info?.params ?? {}, (name) => !onPage.has(name));
  const args = filterKeys(manager.args, (name) => !onPage.has(name));
  const argsOnPage = filterKeys(manager.args, (name) => onPage.has(name));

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
    select({ kind: "manager", id: to });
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
    });
    select(null);
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">{manager.class}</span>
        <h2>{manager.id}</h2>
        {info?.doc && <DocText text={info.doc} />}
      </header>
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
              draft.managers[index].args = { ...changedArgs, ...argsOnPage };
            })
          }
        />
      )}
      {registry && !info && (
        <p className="bad">'{manager.class}' isn't a manager the catalog knows. Add its module under Your code.</p>
      )}
      {!registry && <p className="muted">Reading the catalog…</p>}
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove {manager.id}
        </button>
      </div>
    </div>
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
