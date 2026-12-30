import type { Registry, SpecData } from "../shared/api";
import type { Selection } from "../builder/selection";
import { isPlainObject } from "../shared/json";
import { humanize } from "../shared/words";
import { partNamed, SECTIONS } from "./parts";
import { rowFields } from "./rowFields";
import type { RowField } from "./rowFields";
import type { SpecRow } from "./specRows";

export interface SearchHit {
  key: string;
  label: string;
  /** Where it is, like "Observations › Policy observations" */
  place: string;
  selection: Selection;
  /** The path of the setting to show, for a hit that's a setting */
  setting: string | null;
}

const MAX_HITS = 7;
const MAX_VALUE_LENGTH = 40;

/** A setting's value in one short line. */
function valueText(value: unknown): string {
  if (value === undefined || value === null) return "not set";
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.length > MAX_VALUE_LENGTH ? `${text.slice(0, MAX_VALUE_LENGTH)}…` : text;
}

/** The names of the functions and classes in a row, which code and the docs call it by. */
function codeNames(value: unknown): string {
  const settings = isPlainObject(value) ? value : {};
  const call = isPlainObject(settings.fn) ? settings.fn : {};
  return [call.$fn, settings.type].filter(Boolean).join(" ");
}

function rowHit(row: SpecRow): SearchHit {
  const { part, title } = SECTIONS.find(({ id }) => id === row.section)!;
  const { name } = partNamed(part);
  return {
    key: row.key,
    label: row.name,
    place: title ? `${name} › ${title}` : name,
    selection: row.selection,
    setting: null,
  };
}

function fieldHit(row: SpecRow, field: RowField): SearchHit {
  const { part } = SECTIONS.find(({ id }) => id === row.section)!;
  return {
    key: field.path,
    label: `${humanize(field.name)}: ${valueText(field.value)}`,
    place: `${partNamed(part).name} › ${row.name}`,
    selection: row.selection,
    setting: field.path,
  };
}

/** The rows and settings that contain every word typed. Rows come first, since a name is the likelier thing to type. */
export function searchSpec(query: string, rows: SpecRow[], spec: SpecData, registry: Registry | null): SearchHit[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const matches = (...texts: string[]) => {
    const text = texts.join(" ").toLowerCase();
    return words.every((word) => text.includes(word));
  };
  const classOf = (row: SpecRow) => {
    const { selection } = row;
    if (selection.kind !== "manager" || selection.item) return "";
    return spec.managers.find(({ id }) => id === selection.id)?.class ?? "";
  };
  const foundRows = rows.filter((row) =>
    matches(row.name, row.about, humanize(row.name), codeNames(row.value), classOf(row)),
  );
  const foundFields = rows.flatMap((row) =>
    rowFields(row, spec, registry)
      .filter((field) => matches(field.name, humanize(field.name), valueText(field.value)))
      .map((field) => fieldHit(row, field)),
  );
  return [...foundRows.map(rowHit), ...foundFields].slice(0, MAX_HITS);
}
