type RunnerConfig = Record<string, unknown>;

/** The wandb project a runner config logs to, or undefined if it doesn't log to wandb. */
export function wandbProject(cfg: RunnerConfig): string | undefined {
  const logsToWandb = cfg.logger === "wandb" && typeof cfg.wandb_project === "string";
  return logsToWandb ? (cfg.wandb_project as string) : undefined;
}

/** A runner config that logs to a wandb project. Without a project, it doesn't log to wandb. */
export function withWandbProject(cfg: RunnerConfig, project: string | undefined): RunnerConfig {
  if (project) return { ...cfg, logger: "wandb", wandb_project: project };
  const { logger, wandb_project: _project, ...others } = cfg;
  // Any other logger was put in the config by hand, so keep it
  return logger === undefined || logger === "wandb" ? others : { ...others, logger };
}
