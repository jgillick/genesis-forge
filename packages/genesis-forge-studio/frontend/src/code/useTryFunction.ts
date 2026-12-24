import { useState } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { api, errorMessage } from "../shared/api";
import type { TryResult } from "../shared/api";
import type { CodeRequest } from "./templates";
import type { CodeModule } from "./useCodeModule";

/** Runs the picked function on the robot, in the pose set in the builder. */
export function useTryFunction(request: CodeRequest, code: CodeModule) {
  const { experimentId, spec, posing } = useBuilder();
  const { module, className, fullName } = code;
  const [trying, setTrying] = useState(false);
  const [result, setResult] = useState<TryResult | null>(null);

  /** Save the module, then run the function. */
  const tryIt = async () => {
    // Clear the last result, so it isn't read as the result of the new code
    setResult(null);
    if (!className) return;
    const didSave = await code.save();
    if (!didSave) return;
    setTrying(true);
    // The field's arguments only fit the function the field has
    const args = request.fn === fullName ? (request.args ?? {}) : {};
    const hasArgs = Object.keys(args).length > 0;
    const imports = spec.imports ?? [];
    const allImports = imports.includes(module) ? imports : [...imports, module];
    try {
      const reply = await api.tryFunction(
        experimentId,
        { ...spec, imports: allImports },
        hasArgs ? { $fn: fullName, args } : { $fn: fullName },
        posing.joints ?? {},
      );
      setResult(reply);
      if (!reply.ok && reply.stage === "function") code.showProblem(reply.error ?? null);
    } catch (error) {
      setResult({ ok: false, error: { message: errorMessage(error), line: null } });
    } finally {
      setTrying(false);
    }
  };

  return { trying, result, tryIt };
}

export type FunctionTry = ReturnType<typeof useTryFunction>;
