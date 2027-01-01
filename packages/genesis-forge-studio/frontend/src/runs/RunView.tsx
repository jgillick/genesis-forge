// The page of one training run
import type { Run } from "../shared/api";
import { LogPanel } from "./LogPanel";
import { RunHeader } from "./RunHeader";
import { RunMetrics } from "./RunMetrics";
import { RunProgress } from "./RunProgress";
import { TrainedWith } from "./TrainedWith";
import { useRunEvents } from "./useRunEvents";
import { VideoPanel } from "./VideoPanel";

interface RunViewProps {
  /** The run as it is when the view opens. The event stream updates it from there. */
  initial: Run;
  onChange: (run: Run) => void;
  onDeployOpen: () => void;
}

/** One run: its progress, charts, latest video and output. They update while it trains. */
export function RunView({ initial, onChange, onDeployOpen }: RunViewProps) {
  const { run, lines, latestVideo } = useRunEvents(initial, onChange);
  return (
    <section className="run">
      <RunHeader run={run} onChange={onChange} onDeployOpen={onDeployOpen} />
      <RunProgress run={run} />
      <TrainedWith run={run} />
      <RunMetrics run={run} />
      <div className="run-bottom">
        <VideoPanel runId={run.id} latest={latestVideo} />
        <LogPanel lines={lines} />
      </div>
    </section>
  );
}
