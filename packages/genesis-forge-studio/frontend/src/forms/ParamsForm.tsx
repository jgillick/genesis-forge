import { useContext, useState } from "react";
import { ParamRow } from "./ParamRow";
import { Problems } from "./Problems";
import { UnknownArgRow } from "./UnknownArgRow";
import { FormContext } from "./formContext";
import { shownParams } from "./paramVisibility";
import type { ParamInfo } from "../shared/api";

/** Show up to this many unset settings, dimmed. Hide them behind a button if there are more. */
const MAX_UNSET_SHOWN = 8;

/** What the button that shows and hides the unset settings says. */
function moreSettingsLabel(hiddenCount: number, isExpanded: boolean): string {
  if (isExpanded) return "Fewer settings";
  if (hiddenCount === 1) return "1 more setting, at its default";
  return `${hiddenCount} more settings, at their defaults`;
}

/**
 * The arguments of a class, one row each. An argument that isn't set shows its default, and you
 * click it to set it. Arguments the class doesn't take are shown too, so you can remove them.
 */
export function ParamsForm({
  params,
  args,
  onChange,
  path,
}: {
  params: Record<string, ParamInfo>;
  args: Record<string, unknown>;
  onChange: (args: Record<string, unknown>) => void;
  path: string;
}) {
  const { problems } = useContext(FormContext);
  const [showAll, setShowAll] = useState(false);

  const names = shownParams(params, args);
  const unknownNames = Object.keys(args).filter((name) => !(name in params));

  // A few unset settings are shown dimmed, as a reminder that they exist. Many are hidden behind a button.
  const hasProblems = (name: string) => problems.some((problem) => problem.where.startsWith(`${path}.${name}`));
  const alwaysShown = names.filter((name) => name in args || params[name].required || hasProblems(name));
  const unsetCount = names.length - alwaysShown.length;
  const canHide = unsetCount > MAX_UNSET_SHOWN;
  const visible = canHide && !showAll ? alwaysShown : names;

  return (
    <div className="params">
      <Problems path={path} />
      {visible.map((name) => (
        <ParamRow
          key={name}
          name={name}
          param={params[name]}
          args={args}
          onChange={onChange}
          path={`${path}.${name}`}
        />
      ))}
      {unknownNames.map((name) => (
        <UnknownArgRow key={name} name={name} args={args} onChange={onChange} path={`${path}.${name}`} />
      ))}
      {canHide && (
        <button className="more-settings" onClick={() => setShowAll(!showAll)} aria-expanded={showAll}>
          {moreSettingsLabel(unsetCount, showAll)}
        </button>
      )}
    </div>
  );
}
