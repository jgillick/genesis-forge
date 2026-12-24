// What the builder reads from the server about the spec being built: the catalog, the spec's
// problems, the robot's preview, and the last build. Each hook updates its data as you edit.
import { useCallback, useEffect, useState } from "react";
import {
  api,
  CheckResult,
  errorMessage,
  PreviewStage,
  Registry,
  RobotPreview,
  SpecData,
  SpecProblem,
} from "../shared/api";

// How long to wait after an edit before checking the spec again
const VALIDATE_DELAY_MS = 400;
// How long to wait after an edit before building the robot again
const PREVIEW_DELAY_MS = 800;
// How often to ask what Genesis is doing while it builds the robot
const PREVIEW_STAGE_POLL_MS = 1000;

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

/**
 * What's wrong with the spec, checked again a moment after each edit. The setter is for a save,
 * which gets the problems back from the server too.
 */
export function useProblems(experimentId: string, spec: SpecData | null, codeAllowed: boolean) {
  const [problems, setProblems] = useState<SpecProblem[]>([]);
  useEffect(() => {
    if (!spec) return;
    // A slow reply for an older version of the spec must be ignored. Otherwise it could arrive
    // last and show problems that are already fixed.
    let current = true;
    const timer = setTimeout(() => {
      api.validateSpec(experimentId, spec).then(
        (reply) => current && setProblems(reply.errors),
        () => {}, // Keep the last problems. The next edit checks again.
      );
    }, VALIDATE_DELAY_MS);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [experimentId, spec, codeAllowed]);
  return [problems, setProblems] as const;
}

/** What Genesis is doing while it builds the robot. The first build is slow, so the 3D view says. */
function usePreviewStage(loading: boolean): PreviewStage | null {
  const [stage, setStage] = useState<PreviewStage | null>(null);
  useEffect(() => {
    if (!loading) {
      setStage(null);
      return;
    }
    let current = true;
    const readStage = () =>
      api.previewStage().then(
        (newStage) => current && setStage(newStage),
        () => {}, // This is only a progress note. The preview's own request reports what went wrong.
      );
    readStage();
    const timer = setInterval(readStage, PREVIEW_STAGE_POLL_MS);
    return () => {
      current = false;
      clearInterval(timer);
    };
  }, [loading]);
  return stage;
}

/** The robot as Genesis builds it: its links, joints and sites. */
export function useRobotPreview(experimentId: string, robot: SpecData["scene"]["robot"] | undefined) {
  const [preview, setPreview] = useState<RobotPreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  // Compare the robot's section as JSON, because every spec edit makes a new object. Building the
  // robot is slow, so only do it when the section has really changed.
  const robotJson = JSON.stringify(robot ?? null);

  useEffect(() => {
    const robotSection: unknown = JSON.parse(robotJson);
    if (!robotSection) return;
    let current = true;
    setLoading(true);
    // Clear the last robot's error, which would hide this robot's progress
    setError(null);
    const timer = setTimeout(() => {
      api.robotPreview(experimentId, robotSection).then(
        (newPreview) => {
          if (!current) return;
          setPreview(newPreview);
          setError(null);
          setLoading(false);
        },
        (failure) => {
          if (!current) return;
          setError(errorMessage(failure));
          setLoading(false);
        },
      );
    }, PREVIEW_DELAY_MS);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [experimentId, robotJson]);

  const stage = usePreviewStage(loading);
  return { preview, error, loading, stage, ready: Boolean(preview) && !loading && !error };
}

/** The result of a build that worked, and the spec that was built. */
export interface LastBuild {
  result: CheckResult;
  spec: SpecData;
}

/**
 * The last build that worked. It gives the observation table its sizes, and shows which items
 * have changed since the build. It's kept in the tab's session storage, so a reload doesn't lose
 * a build that took a while.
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
