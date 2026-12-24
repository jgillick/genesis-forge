// The settings of an item, apart from the keys that have rows of their own
import type { ParamInfo, Schema } from "../shared/api";
import { filterKeys } from "../shared/json";

/** Settings of an item that nothing reads, by the name of the item's config class */
const UNUSED_ITEM_SETTINGS: Record<string, string[]> = { ObservationConfig: ["description", "units"] };

/**
 * Splits an item's keys into the ones that have rows of their own, like its function and weight,
 * and its other settings, which a form can list.
 */
export function splitItem(item: Schema, term: Record<string, unknown>) {
  const properties = item.properties ?? {};
  // These keys have rows of their own, or are shown elsewhere. The function's arguments belong in
  // `fn`, so the deprecated `params` key isn't offered.
  const separateKeys = ["weight", "time_out", ...(properties.fn ? ["fn", "params"] : [])].filter(
    (key) => properties[key],
  );
  const isSeparate = (key: string) => separateKeys.includes(key);
  const separateArgs = filterKeys(term, isSeparate);
  const settingArgs = filterKeys(term, (key) => !isSeparate(key));

  const unusedKeys = UNUSED_ITEM_SETTINGS[item.title ?? ""] ?? [];
  const isHidden = (key: string) => unusedKeys.includes(key) && !(key in term);
  const settings = filterKeys(properties, (key) => !isSeparate(key) && !isHidden(key));
  const settingParams = Object.entries(settings).map(([key, schema]): [string, ParamInfo] => {
    const required = (item.required ?? []).includes(key);
    return [key, { required, schema }];
  });
  return { separateKeys, separateArgs, settingArgs, settingParams: Object.fromEntries(settingParams) };
}
