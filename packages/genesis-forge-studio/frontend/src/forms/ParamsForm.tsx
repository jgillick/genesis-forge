import { useContext, useEffect, useState } from "react";
import { ParamRow } from "./ParamRow";
import { Problems } from "./Problems";
import { UnknownArgRow } from "./UnknownArgRow";
import { FormContext, ShowAllSettingsContext } from "./formContext";
import { shownParams } from "./paramVisibility";
import type { ParamInfo } from "../shared/api";

/** What the button that shows and hides the unset settings says. */
function moreSettingsLabel(hiddenCount: number, isExpanded: boolean): string {
  const isOne = hiddenCount === 1;
  if (isExpanded)
    return isOne ? "Hide the setting you haven't changed" : `Hide the ${hiddenCount} settings you haven't changed`;
  return isOne ? "1 more setting, at its default" : `${hiddenCount} more settings, at their defaults`;
}

/**
 * The arguments of a class, one row each. The ones that aren't set are behind a button, so a form
 * starts with what the spec says, unless it has the room for them all. They show their defaults, and you click one to set it. Arguments the class doesn't take are shown too, so you can remove them.
 */
export function ParamsForm({
  params,
  args,
  onChange,
  path,
  canUnset = true,
}: {
  params: Record<string, ParamInfo>;
  args: Record<string, unknown>;
  onChange: (args: Record<string, unknown>) => void;
  path: string;
  /** Whether you can go back to the defaults. Turn it off for settings whose defaults the studio doesn't know. */
  canUnset?: boolean;
}) {
  const { problems, shownSetting } = useContext(FormContext);
  const hasRoom = useContext(ShowAllSettingsContext);
  const [isExpanded, setIsExpanded] = useState(false);
  const showAll = hasRoom || isExpanded;

  const names = shownParams(params, args);
  const unknownNames = Object.keys(args).filter((name) => !(name in params));

  const hasProblems = (name: string) => problems.some((problem) => problem.where.startsWith(`${path}.${name}`));
  const alwaysShown = names.filter((name) => name in args || params[name].required || hasProblems(name));
  const unsetCount = names.length - alwaysShown.length;
  const visible = showAll ? names : alwaysShown;

  // The search can go to a setting that isn't set
  const isSettingHidden = names.some((name) => !alwaysShown.includes(name) && `${path}.${name}` === shownSetting?.path);
  useEffect(() => {
    if (isSettingHidden) setIsExpanded(true);
  }, [isSettingHidden, shownSetting]);

  return (
    <div className="params">
      <Problems path={path} />
      {/* A form inside one of the settings starts folded, or it could bury the settings after it */}
      <ShowAllSettingsContext.Provider value={false}>
        {visible.map((name) => (
          <ParamRow
            key={name}
            name={name}
            param={params[name]}
            args={args}
            onChange={onChange}
            path={`${path}.${name}`}
            canUnset={canUnset}
          />
        ))}
      </ShowAllSettingsContext.Provider>
      {unknownNames.map((name) => (
        <UnknownArgRow key={name} name={name} args={args} onChange={onChange} path={`${path}.${name}`} />
      ))}
      {unsetCount > 0 && !hasRoom && (
        <button className="more-settings" onClick={() => setIsExpanded(!isExpanded)} aria-expanded={isExpanded}>
          {moreSettingsLabel(unsetCount, isExpanded)}
        </button>
      )}
    </div>
  );
}
