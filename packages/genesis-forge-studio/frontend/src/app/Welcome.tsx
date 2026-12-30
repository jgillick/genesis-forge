import type { Example, Experiment } from "../shared/api";
import { NewSpecForm } from "./NewSpecForm";

interface WelcomeProps {
  examples: Example[];
  onCreated: (experiment: Experiment) => void;
}

/** The page of a workspace that has no specs, with a form to make the first one. */
export function Welcome({ examples, onCreated }: WelcomeProps) {
  return (
    <div className="empty welcome">
      <h2>Start your first experiment</h2>
      <p className="muted">
        An experiment is an environment for your robot to learn in: its scene, what it controls and senses, and what
        it's rewarded for.
      </p>
      <div className="welcome-form">
        <NewSpecForm specs={[]} examples={examples} onCreated={onCreated} />
      </div>
    </div>
  );
}
