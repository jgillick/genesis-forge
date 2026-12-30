import { CrossIcon } from "../shared/CrossIcon";
import { AnyInput } from "./AnyInput";
import { Problems } from "./Problems";
import { filterKeys } from "../shared/json";

/** An argument that the class doesn't take, with a button to remove it. */
export function UnknownArgRow({
  name,
  args,
  onChange,
  path,
}: {
  name: string;
  /** All the arguments that are set, which `onChange` gets a changed copy of */
  args: Record<string, unknown>;
  onChange: (args: Record<string, unknown>) => void;
  /** Where the server reports this argument's problems */
  path: string;
}) {
  return (
    <div className="param">
      <div className="param-name">
        <span className="mono bad" title="Not an argument of this class">
          {name}
        </span>
      </div>
      <div className="param-value">
        <div className="param-row">
          <div className="param-control">
            <AnyInput label={name} value={args[name]} onChange={(value) => onChange({ ...args, [name]: value })} />
          </div>
          <button
            className="icon-button"
            title="Remove"
            aria-label={`Remove ${name}`}
            onClick={() => onChange(filterKeys(args, (key) => key !== name))}
          >
            <CrossIcon />
          </button>
        </div>
        <Problems path={path} />
      </div>
    </div>
  );
}
