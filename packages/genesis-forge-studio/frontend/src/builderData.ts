// What the builder reads from the server about the spec being built, each kept up to date
// as it's edited: the catalog, the spec's problems, the robot, and the last build
import { useCallback, useEffect, useState } from "react";
import { api, CheckResult, errorMessage, PreviewStage, Registry, RobotPreview, SpecData, SpecProblem } from "./api";

// How long edits settle before the spec is checked again, or the robot rebuilt
const VALIDATE_DELAY_MS = 400;
const PREVIEW_DELAY_MS = 800;
const PREVIEW_STAGE_POLL_MS = 1000;

/**
 * The catalog of managers and functions, and the modules of your own next to the spec.
 * Both are read again when the spec's imports change, when ``reread`` says a module was saved, or
 * when the workspace's code is allowed to run, without which your modules can't be imported.
 */
export function useCatalog(experimentId: string, spec: SpecData | null, codeAllowed: boolean) {
  const [registry, setRegistry] = useState<Registry | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [modules, setModules] = useState<string[]>([]);
  const [saves, setSaves] = useState(0);
  const loaded = spec !== null;
  // Compare the imports as JSON, because every spec edit makes a new list
  const imports = JSON.stringify(spec?.imports ?? []);
  // Without your own modules, the catalog still has everything built in
  const readable = codeAllowed ? imports : "[]";

  useEffect(() => {
    if (!loaded) return;
    // A slow reply for older imports or code must be ignored, or it could replace the newer one
    let current = true;
    api.registry(experimentId, JSON.parse(readable)).then(
      (r) => {
        if (!current) return;
        setRegistry(r);
        setError(null);
      },
      (e) => current && setError(errorMessage(e)),
    );
    return () => {
      current = false;
    };
  }, [experimentId, readable, saves, loaded]);

  useEffect(() => {
    let current = true;
    api.codeModules(experimentId).then(
      (r) => current && setModules(r.modules),
      () => undefined,
    );
    return () => {
      current = false;
    };
  }, [experimentId, saves]);

  const reread = useCallback(() => setSaves((n) => n + 1), []);
  return { registry, error, modules, reread };
}

/** What's wrong with the spec, checked again a moment after each edit. Saving sets them too. */
export function useProblems(experimentId: string, spec: SpecData | null, codeAllowed: boolean) {
  const [problems, setProblems] = useState<SpecProblem[]>([]);
  useEffect(() => {
    if (!spec) return;
    // A slow reply for an older version of the spec must be ignored. Otherwise it could arrive
    // last and show problems that are already fixed.
    let current = true;
    const timer = setTimeout(() => {
      api.validateSpec(experimentId, spec).then(
        (r) => current && setProblems(r.errors),
        () => undefined,
      );
    }, VALIDATE_DELAY_MS);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [experimentId, spec, codeAllowed]);
  return [problems, setProblems] as const;
}

/** The robot as Genesis builds it: its links' meshes, joints and frames. */
export function useRobotPreview(experimentId: string, robot: SpecData["scene"]["robot"] | undefined) {
  const [preview, setPreview] = useState<RobotPreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  // By its contents, so it's rebuilt only when the robot's own section changes: building it
  // is slow, and every edit copies the spec, robot and all
  const robotJson = JSON.stringify(robot ?? null);

  useEffect(() => {
    const body = JSON.parse(robotJson);
    if (!body) return;
    let current = true;
    setLoading(true);
    // The last robot's error would hide this one's progress
    setError(null);
    const timer = setTimeout(() => {
      api.robotPreview(experimentId, body).then(
        (p) => {
          if (!current) return;
          setPreview(p);
          setError(null);
          setLoading(false);
        },
        (e) => {
          if (!current) return;
          setError(errorMessage(e));
          setLoading(false);
        },
      );
    }, PREVIEW_DELAY_MS);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [experimentId, robotJson]);

  // What Genesis is doing while it builds, asked for every second, since the first build is slow
  const [stage, setStage] = useState<PreviewStage | null>(null);
  useEffect(() => {
    if (!loading) {
      setStage(null);
      return;
    }
    let current = true;
    const ask = () =>
      api.previewStage().then(
        (s) => current && setStage(s),
        () => {}, // Only a progress note: the preview's own request reports what went wrong
      );
    ask();
    const timer = setInterval(ask, PREVIEW_STAGE_POLL_MS);
    return () => {
      current = false;
      clearInterval(timer);
    };
  }, [loading]);

  return { preview, error, loading, stage, ready: Boolean(preview) && !loading && !error };
}

/** A build that worked, and the spec it built. */
export interface LastBuild {
  result: CheckResult;
  spec: SpecData;
}

/**
 * The last build that worked, so observation sizes stay known after its banner is dismissed,
 * and are known to be stale for an item changed since. Kept for the tab's session, since a
 * build takes a while and a reload would otherwise forget it.
 */
export function useLastBuild(experimentId: string) {
  const key = `gf-studio:built:${experimentId}`;
  // Read storage once. The app makes a new builder for each experiment.
  const [built, setBuilt] = useState<LastBuild | null>(() => {
    try {
      return JSON.parse(sessionStorage.getItem(key) ?? "null");
    } catch {
      return null;
    }
  });
  const remember = useCallback(
    (build: LastBuild) => {
      setBuilt(build);
      sessionStorage.setItem(key, JSON.stringify(build));
    },
    [key],
  );
  return { built, remember };
}
