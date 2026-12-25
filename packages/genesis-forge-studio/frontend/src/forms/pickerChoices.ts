// The choices of a picker, and searching them

export interface Choice {
  /** The value onPick gets, like the registry name "rewards.base_height", or WRITE_YOUR_OWN */
  name: string;
  /** The name shown in the list */
  short: string;
  /** The heading above it when you browse the list, like its module */
  group: string;
  about: string;
  tags: string[];
  /** The text a search looks in, in lower case: the name, group, tags and whole docstring */
  text: string;
  /** Shown apart from the others, at the end of the list, like writing your own */
  extra?: boolean;
}

/** Every tag the choices have, the most used first. */
export function tagsByUse(choices: Choice[]): string[] {
  const counts = new Map<string, number>();
  for (const tag of choices.flatMap((choice) => choice.tags)) {
    counts.set(tag, (counts.get(tag) ?? 0) + 1);
  }
  const byUse = [...counts].sort(
    ([firstTag, firstCount], [secondTag, secondCount]) => secondCount - firstCount || firstTag.localeCompare(secondTag),
  );
  return byUse.map(([tag]) => tag);
}

/** The choices that contain every word typed. Those with all the words in their name come first. */
export function searchChoices(choices: Choice[], query: string): Choice[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return choices;
  const isInName = (choice: Choice) => words.every((word) => choice.name.toLowerCase().includes(word));
  const found = choices.filter((choice) => words.every((word) => choice.text.includes(word)));
  const foundByName = found.filter(isInName);
  const foundByText = found.filter((choice) => !isInName(choice));
  return [...foundByName, ...foundByText];
}
