import { useContext, useMemo } from "react";
import { FUNCTION_KINDS } from "../code/templates";
import { Picker } from "./Picker";
import type { PickerProps } from "./Picker";
import { FormContext, WRITE_YOUR_OWN } from "./formContext";
import type { Choice } from "./pickerChoices";
import type { FunctionInfo } from "../shared/api";
import { fitsCategory } from "../shared/schemas";
import { aboutOf, moduleOf } from "../shared/words";

/** A function of the catalog as a choice in the list. */
function functionChoice(name: string, info: FunctionInfo): Choice {
  const module = moduleOf(name);
  const tags = info.tags ?? [];
  return {
    name,
    short: module ? name.slice(module.length + 1) : name,
    group: module,
    about: aboutOf(info.doc),
    tags,
    text: `${name} ${tags.join(" ")} ${info.doc ?? ""}`.toLowerCase(),
  };
}

/** The choice that opens the code editor on a new function. */
function writeYourOwnChoice(noun: string): Choice {
  const label = `Write your own ${noun}…`;
  return {
    name: WRITE_YOUR_OWN,
    short: label,
    group: "",
    about: "A new function in your own module, from a template",
    tags: [],
    text: label.toLowerCase(),
    extra: true,
  };
}

type FnPickerProps = Pick<PickerProps, "value" | "placeholder" | "onPick" | "className"> & {
  /** The kind of function to offer, like "reward", or "any" */
  category: string;
};

/** Picks an MDP function of one category, or writing your own. */
export function FnPicker({ category, ...pickerProps }: FnPickerProps) {
  const { registry, code } = useContext(FormContext);
  const choices = useMemo(() => {
    const offered = Object.entries(registry?.functions ?? {})
      .filter(([, info]) => !info.deprecated && fitsCategory(info.category, category))
      .map(([name, info]) => functionChoice(name, info));
    const kind = FUNCTION_KINDS[category];
    if (kind && code) offered.push(writeYourOwnChoice(kind.noun));
    return offered;
  }, [registry, code, category]);
  return <Picker choices={choices} {...pickerProps} />;
}
