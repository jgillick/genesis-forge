// What the Add buttons offer, besides functions: managers, sensors and shapes of objects
import type { Registry } from "../shared/api";
import type { Choice } from "../forms/pickerChoices";
import { QUICK_SENSORS } from "../robot/quickSensors";
import { aboutOf } from "../shared/words";
import { sectionsForType } from "./parts";
import type { SectionId } from "./parts";

/** The managers to offer in a section. The section for your own code has all of your own managers. */
export function managerChoices(section: SectionId, registry: Registry | null): Choice[] {
  const offered = Object.entries(registry?.managers ?? {}).filter(([name, info]) => {
    // Your own class is named with its module, like "gait.GaitCommandManager"
    const isInYourCode = section === "code" && name.includes(".");
    return !info.deprecated && (isInYourCode || sectionsForType(info.type).items === section);
  });
  const choices = offered.map(([name, info]) => {
    const about = aboutOf(info.doc);
    return { name, short: name, group: "", about, tags: [], text: `${name} ${about} ${info.doc}`.toLowerCase() };
  });
  return choices.sort((before, after) => before.name.localeCompare(after.name));
}

/** The sensors you can add, with the most used ones first. */
export function sensorChoices(registry: Registry | null): Choice[] {
  const rankOf = (type: string) => (QUICK_SENSORS.includes(type) ? QUICK_SENSORS.indexOf(type) : QUICK_SENSORS.length);
  const sensors = Object.entries(registry?.sensors ?? {});
  sensors.sort(([before], [after]) => rankOf(before) - rankOf(after) || before.localeCompare(after));
  const choices = sensors.map(([type, info]) => {
    const about = aboutOf(info.doc);
    return {
      name: type,
      short: type,
      group: QUICK_SENSORS.includes(type) ? "Most used" : "More sensors",
      about,
      tags: [],
      text: `${type} ${about} ${info.doc}`.toLowerCase(),
    };
  });
  return choices;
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
