// What the outline's pickers offer: managers, sensors and shapes of objects
import type { Registry } from "../shared/api";
import type { Choice } from "../forms/pickerChoices";
import { QUICK_SENSORS } from "../robot/quickSensors";
import { aboutOf } from "../shared/words";
import { OTHER, purposeOf, PURPOSES } from "./purposes";

/** The managers you can add. You can search by class name, plain name (like "Rewards") or description. */
export function managerChoices(registry: Registry | null): Choice[] {
  const available = Object.entries(registry?.managers ?? {}).filter(([, info]) => !info.deprecated);
  const choices = available.map(([name, info]) => {
    const purpose = purposeOf(info.type);
    const plainName = purpose.types[info.type] ?? "";
    // "Other" isn't something you'd search for
    const searchableGroup = purpose === OTHER ? "" : purpose.title;
    return {
      name,
      short: name,
      group: purpose.title,
      about: aboutOf(info.doc),
      tags: [],
      text: `${name} ${plainName} ${searchableGroup} ${info.doc}`.toLowerCase(),
      order: PURPOSES.indexOf(purpose),
    };
  });
  return choices.sort((before, after) => before.order - after.order || before.name.localeCompare(after.name));
}

/** The sensors you can add, with the most used ones first. */
export function sensorChoices(registry: Registry | null): Choice[] {
  const rankOf = (type: string) => (QUICK_SENSORS.includes(type) ? QUICK_SENSORS.indexOf(type) : QUICK_SENSORS.length);
  const sensors = Object.entries(registry?.sensors ?? {});
  sensors.sort(([before], [after]) => rankOf(before) - rankOf(after) || before.localeCompare(after));
  return sensors.map(([type, info]) => ({
    name: type,
    short: type,
    group: QUICK_SENSORS.includes(type) ? "Most used" : "More sensors",
    about: aboutOf(info.doc),
    tags: [],
    text: `${type} ${info.doc}`.toLowerCase(),
  }));
}

/** The shapes of objects you can add. */
export function shapeChoices(registry: Registry | null): Choice[] {
  const shapes = registry?.object_shapes ?? [];
  return shapes.map(({ name }) => ({
    name,
    short: name,
    group: "Shapes",
    about: "Obstacles, goals or anything else to put in the scene",
    tags: [],
    text: `${name} object obstacle goal`.toLowerCase(),
  }));
}
