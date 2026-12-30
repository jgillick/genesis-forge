import { useMemo } from "react";
import { Picker } from "../forms/Picker";
import type { Choice } from "../forms/pickerChoices";
import type { Example, Experiment } from "../shared/api";

/** What starts a blank spec, as api.newSpec takes it. */
export const BLANK = "blank";

const BLANK_ABOUT = "A Go2 on flat ground, with no actions, observations or rewards";

function startChoice(id: string, name: string, group: string, about = ""): Choice {
  return { name: id, short: name, group, about, tags: [], text: `${name} ${group} ${about}`.toLowerCase() };
}

interface StartFromPickerProps {
  /** BLANK, or the id of an example or a spec */
  value: string;
  examples: Example[];
  specs: Experiment[];
  onPick: (id: string) => void;
}

/** Picks what a new spec starts as: a blank one, or a copy of an example or another spec. */
export function StartFromPicker({ value, examples, specs, onPick }: StartFromPickerProps) {
  const choices = useMemo(
    () => [
      startChoice(BLANK, "Blank template", "From scratch", BLANK_ABOUT),
      ...examples.map(({ id, name }) => startChoice(id, name, "Examples")),
      // Two specs can have the same name, so show each one's file, which its id has after "spec:"
      ...specs.map(({ id, name }) => startChoice(id, name, "Copy one of yours", id.replace(/^spec:/, ""))),
    ],
    [examples, specs],
  );
  return (
    <div className="start-from" role="group" aria-label="Start from">
      <span aria-hidden>Start from</span>
      <Picker
        className="fn-pick"
        choices={choices}
        value={value}
        placeholder="Pick one"
        searchHint="Find an example or an experiment"
        onPick={onPick}
      />
    </div>
  );
}
