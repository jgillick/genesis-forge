import { useContext } from "react";
import { AnyInput } from "./AnyInput";
import { DocText } from "./DocText";
import { ParamsForm } from "./ParamsForm";
import type { PartFieldProps } from "./fieldProps";
import { FormContext } from "./formContext";
import { isPlainObject } from "../shared/json";

/** An instance of a value class, like NoisyValue, and its arguments. */
export function ObjField({ name, value, onChange, path }: PartFieldProps & { name?: string }) {
  const { registry } = useContext(FormContext);
  const objValue = isPlainObject(value) ? value : {};
  const className = String(objValue.$obj ?? name ?? "");
  const info = registry?.values[className];
  if (!info) return <AnyInput value={value} onChange={onChange} />;
  return (
    <div className="fn-field">
      {info.doc && <DocText text={info.doc} />}
      <ParamsForm
        params={info.params}
        args={isPlainObject(objValue.args) ? objValue.args : {}}
        path={`${path}.args`}
        onChange={(args) => onChange({ $obj: className, args })}
      />
    </div>
  );
}
