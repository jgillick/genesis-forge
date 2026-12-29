import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { api, errorMessage } from "../shared/api";
import type { Experiment, Run } from "../shared/api";
import { useMenu } from "./useMenu";

interface LaunchFormProps {
  experiment: Experiment;
  /** The managers a spec needs to train and doesn't have, to warn about */
  missingManagers: string[];
  onStarted: (run: Run) => void;
  onError: (message: string) => void;
  /** Whether the studio shows an alert when a run finishes or fails */
  alerts: boolean;
  onAlertsChange: (on: boolean) => void;
}

/** The Train button. It opens a form that starts a run, with how much to train and on which device. */
export function LaunchForm({
  experiment,
  missingManagers,
  onStarted,
  onError,
  alerts,
  onAlertsChange,
}: LaunchFormProps) {
  const { num_envs: defaultNumEnvs, max_iterations: defaultIterations } = experiment.defaults;
  const [numEnvs, setNumEnvs] = useState(defaultNumEnvs);
  const [iterations, setIterations] = useState(defaultIterations);
  const [device, setDevice] = useState("gpu");
  const [starting, setStarting] = useState(false);
  const { open, setOpen, container, button } = useMenu();

  // Go back to the defaults when another experiment is picked, or a saved spec changes its own
  useEffect(() => {
    setNumEnvs(defaultNumEnvs);
    setIterations(defaultIterations);
  }, [experiment.id, defaultNumEnvs, defaultIterations]);

  const start = async (event: FormEvent) => {
    event.preventDefault();
    setStarting(true);
    try {
      const run = await api.startRun({
        experiment_id: experiment.id,
        num_envs: numEnvs,
        max_iterations: iterations,
        device,
      });
      onStarted(run);
      setOpen(false);
    } catch (error) {
      onError(errorMessage(error));
    } finally {
      setStarting(false);
    }
  };

  if (experiment.unsupported) {
    return <span className="launch-warning">The studio can't run this experiment: {experiment.unsupported}.</span>;
  }
  return (
    <div className="launch" ref={container}>
      <button ref={button} className="button primary" onClick={() => setOpen(!open)} aria-expanded={open}>
        Train <span aria-hidden>▾</span>
      </button>
      {open && (
        <form className="popover launch-form" onSubmit={start}>
          <label>
            Environments
            <input
              className="input"
              type="number"
              min={1}
              value={numEnvs}
              onChange={(event) => setNumEnvs(Number(event.target.value))}
              required
              autoFocus
            />
          </label>
          <label>
            Iterations
            <input
              className="input"
              type="number"
              min={1}
              value={iterations}
              onChange={(event) => setIterations(Number(event.target.value))}
              required
            />
          </label>
          <label>
            Device
            <select className="input" value={device} onChange={(event) => setDevice(event.target.value)}>
              <option value="gpu">GPU</option>
              <option value="cpu">CPU</option>
            </select>
          </label>
          <label className="launch-alerts">
            <input type="checkbox" checked={alerts} onChange={(event) => onAlertsChange(event.target.checked)} />
            Alert me when a run ends
          </label>
          {missingManagers.length > 0 && (
            <div className="launch-missing" role="alert">
              Add these managers first, or the run will fail or learn nothing:
              <ul>
                {missingManagers.map((manager) => (
                  <li key={manager}>{manager}</li>
                ))}
              </ul>
            </div>
          )}
          <button className="button primary" type="submit" disabled={starting}>
            {starting ? "Starting…" : "Start run"}
          </button>
        </form>
      )}
    </div>
  );
}
