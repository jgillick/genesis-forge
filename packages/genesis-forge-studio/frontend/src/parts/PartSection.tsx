import { PartRow } from "./PartRow";
import { ListManager } from "./ListManager";
import { partNamed } from "./parts";
import type { Section } from "./parts";
import { SectionAdd } from "./SectionAdd";
import type { SpecRow } from "./specRows";
import { useProblemRows } from "./useProblemRows";

interface PartSectionProps {
  section: Section;
  /** The section's rows, managers of lists included */
  rows: SpecRow[];
  openRow: string | null;
  isWide: boolean;
  /** What to add, if training needs this section and it's empty */
  todo?: string;
}

/** A section of a part. Each manager with a list of items has a heading of its own, above its items. */
export function PartSection({ rows, todo, ...shared }: PartSectionProps) {
  const managers = rows.filter(({ isList }) => isList);
  const isIn = ({ selection }: SpecRow, manager: SpecRow) =>
    selection.kind === "manager" && manager.selection.kind === "manager" && selection.id === manager.selection.id;
  const others = rows.filter((row) => !managers.some((manager) => isIn(row, manager)));
  const hasOwnGroup = others.length > 0 || managers.length === 0;
  return (
    <>
      {hasOwnGroup && <Group {...shared} rows={others} todo={todo} />}
      {managers.map((manager, index) => (
        <Group
          {...shared}
          key={manager.key}
          manager={manager}
          rows={rows.filter((row) => !row.isList && isIn(row, manager))}
          todo={index === 0 && !hasOwnGroup ? todo : undefined}
        />
      ))}
    </>
  );
}

interface GroupProps extends PartSectionProps {
  /** The manager that the rows are in, if they have one to themselves */
  manager?: SpecRow;
}

function Group({ section, manager, rows, openRow, isWide, todo }: GroupProps) {
  const { rowsWithProblems } = useProblemRows();
  // The events are listed by when they happen, apart from their manager
  const isOnlyManager = section.id === "event-managers";
  const isEmpty = !todo && !isOnlyManager && rows.length === 0;
  const add = <SectionAdd section={section.id} managerId={manager?.name} />;
  return (
    <section className="part-section" aria-label={section.title ?? partNamed(section.part).name}>
      {manager ? (
        <ListManager
          manager={manager}
          title={section.title}
          isOpen={manager.key === openRow}
          isWide={isWide}
          hasProblems={rowsWithProblems.has(manager.key)}
        >
          {!todo && add}
        </ListManager>
      ) : (
        <header className="part-section-head">
          {section.title && <h2>{section.title}</h2>}
          {!todo && <div className="part-section-adds">{add}</div>}
        </header>
      )}
      {section.about && <p className="part-section-about">{section.about}</p>}
      {todo && (
        <>
          <SectionAdd section={section.id} managerId={manager?.name} todo={todo} />
          <p className="muted small">It can't train without this.</p>
        </>
      )}
      {isEmpty && <p className="muted part-section-empty">None yet.</p>}
      {rows.length > 0 && (
        <div className="part-rows">
          {rows.map((row) => (
            <PartRow
              key={row.key}
              row={row}
              isOpen={row.key === openRow}
              isWide={isWide}
              hasProblems={rowsWithProblems.has(row.key)}
            />
          ))}
        </div>
      )}
    </section>
  );
}
