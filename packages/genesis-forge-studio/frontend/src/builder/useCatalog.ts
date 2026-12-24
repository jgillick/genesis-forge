// The catalog of classes and functions a spec can use
import { useCallback, useEffect, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { Registry, SpecData } from "../shared/api";

/**
 * The catalog of managers and functions, and the names of your own modules next to the spec.
 * Call ``reread`` after saving a module, to read both again. The catalog is also read again when
 * the spec's imports change, and when you allow the workspace's code to run.
 */
export function useCatalog(experimentId: string, spec: SpecData | null, codeAllowed: boolean) {
  const [registry, setRegistry] = useState<Registry | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [modules, setModules] = useState<string[]>([]);
  // Counts the calls to reread. A new count makes the effects below run again.
  const [rereads, setRereads] = useState(0);
  const loaded = spec !== null;
  // Compare the imports as JSON, because every spec edit makes a new list
  const imports = JSON.stringify(spec?.imports ?? []);
  // Your modules can't be imported until their code is allowed to run. Without them, the catalog
  // still has everything built in.
  const importsToRead = codeAllowed ? imports : "[]";

  useEffect(() => {
    if (!loaded) return;
    // A slow reply for older imports or code must be ignored, or it could replace the newer one
    let current = true;
    api.registry(experimentId, JSON.parse(importsToRead)).then(
      (newRegistry) => {
        if (!current) return;
        setRegistry(newRegistry);
        setError(null);
      },
      (failure) => current && setError(errorMessage(failure)),
    );
    return () => {
      current = false;
    };
  }, [experimentId, importsToRead, rereads, loaded]);

  useEffect(() => {
    let current = true;
    api.codeModules(experimentId).then(
      (reply) => current && setModules(reply.modules),
      () => {}, // Keep the last list. The builder works without it.
    );
    return () => {
      current = false;
    };
  }, [experimentId, rereads]);

  const reread = useCallback(() => setRereads((count) => count + 1), []);
  return { registry, error, modules, reread };
}
