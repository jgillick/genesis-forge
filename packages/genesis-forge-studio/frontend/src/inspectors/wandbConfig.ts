import { isPlainObject } from "../shared/json";

type RunnerConfig = Record<string, unknown>;

// rsl_rl's own name for its wandb logger, and an older one. A test checks that the server has the
// same ones, in its logs_to_wandb.
const WANDB_LOGGERS: unknown[] = ["WandbLogWriter", "wandb"];

/** Whether a runner config's logger is wandb. It's a name, or an object with a `class_name`. */
function isWandb(logger: unknown): boolean {
  const name = isPlainObject(logger) ? logger.class_name : logger;
  return WANDB_LOGGERS.includes(name);
}

/** The wandb project a runner config logs to, or undefined if it doesn't log to wandb. */
export function wandbProject(cfg: RunnerConfig): string | undefined {
  const logsToWandb = isWandb(cfg.logger);
  if (!logsToWandb) return undefined;
  const project = isPlainObject(cfg.logger) ? cfg.logger.project_name : cfg.wandb_project;
  return typeof project === "string" ? project : undefined;
}

/** A runner config that logs to a wandb project. Without a project, it doesn't log to wandb. */
export function withWandbProject(cfg: RunnerConfig, project: string | undefined): RunnerConfig {
  // Another setting changed, so leave a logger that was written by hand as it is
  const isUnchanged = (project ?? "") === (wandbProject(cfg) ?? "");
  if (isUnchanged) return cfg;

  const { logger, wandb_project: _project, ...others } = cfg;
  if (!project) return others;
  const hasLoggerObject = isWandb(logger) && isPlainObject(logger);
  if (hasLoggerObject) return { ...others, logger: { ...logger, project_name: project } };
  return { ...others, logger: "wandb", wandb_project: project };
}
