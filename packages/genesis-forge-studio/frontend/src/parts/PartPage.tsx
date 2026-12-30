import { useBuilder } from "../builder/BuilderContext";
import { ShowAllSettingsContext } from "../forms/formContext";
import { CrossIcon } from "../shared/CrossIcon";
import type { NeededPart } from "./missingParts";
import { PartSection } from "./PartSection";
import { partNamed, SECTIONS } from "./parts";
import type { PartId } from "./parts";
import { RowSettings } from "./RowSettings";

interface PartPageProps {
  part: PartId;
  /** The key of the row that's open, if one is */
  openRow: string | null;
  missing: NeededPart[];
  /** Whether there's room to show the open row's settings beside the list, rather than in it */
  isWide: boolean;
}

/** One part of the spec: its sections, with a row for each thing in them, and the open row's settings. */
export function PartPage({ part, openRow, missing, isWide }: PartPageProps) {
  const { rows, select } = useBuilder();
  const { name, about } = partNamed(part);

  const sections = SECTIONS.filter((section) => section.part === part)
    .map((section) => ({ section, rows: rows.filter((row) => row.section === section.id) }))
    .filter(({ section, rows: inSection }) => !section.isOptional || inSection.length > 0);

  // Beside the list there's always room for settings, so start with the first row's, rather than a manager's
  const listed = sections.flatMap(({ rows: inSection }) => inSection);
  const beside = isWide
    ? (listed.find(({ key }) => key === openRow) ?? listed.find(({ isList }) => !isList))
    : undefined;
  const openKey = beside?.key ?? openRow;

  return (
    <>
      <header className="part-head">
        <h1>{name}</h1>
        <button
          className="icon-button"
          onClick={() => select(null)}
          title={isWide ? "Close, and show the robot" : "Close"}
          aria-label="Close the panel"
        >
          <CrossIcon />
        </button>
        <p className="part-about">{about}</p>
      </header>
      {part === "robot" ? (
        // There's only ever one robot, so it needs no list
        <RowSettings selection={{ kind: "scene", part: "robot" }} />
      ) : (
        <div className="part-list">
          {sections.map(({ section, rows: inSection }) => (
            <PartSection
              key={section.id}
              section={section}
              rows={inSection}
              openRow={openKey}
              isWide={isWide}
              todo={missing.find((needed) => needed.section === section.id)?.todo}
            />
          ))}
        </div>
      )}
      {beside && (
        <section className="part-detail" key={beside.key} aria-label={beside.name}>
          <h2 className="mono">{beside.name}</h2>
          <ShowAllSettingsContext.Provider value>
            <RowSettings selection={beside.selection} />
          </ShowAllSettingsContext.Provider>
        </section>
      )}
    </>
  );
}
