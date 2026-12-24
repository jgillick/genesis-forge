import type { Checkpoint } from "../shared/api";

interface CheckpointSelectProps {
  /** The latest first */
  checkpoints: Checkpoint[];
  value: string;
  onChange: (file: string) => void;
}

export function CheckpointSelect({ checkpoints, value, onChange }: CheckpointSelectProps) {
  return (
    <label className="deploy-checkpoint">
      Checkpoint
      <select className="input" value={value} onChange={(event) => onChange(event.target.value)}>
        {checkpoints.map((checkpoint, index) => (
          <option key={checkpoint.file} value={checkpoint.file}>
            Iteration {checkpoint.iteration.toLocaleString()}
            {index === 0 && " (latest)"}
          </option>
        ))}
      </select>
    </label>
  );
}
