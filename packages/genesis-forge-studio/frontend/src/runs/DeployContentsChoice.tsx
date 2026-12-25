import type { DeployContents } from "../shared/api";

const CHOICES: { contents: DeployContents; name: string; description: string }[] = [
  {
    contents: "bundle",
    name: "Bundle only",
    description: "For a robot that already has a control program.",
  },
  {
    contents: "starter_kit",
    name: "Robot starter kit",
    description: "The bundle, plus a Python script to connect to your robot's sensors and motors.",
  },
];

interface DeployContentsChoiceProps {
  value: DeployContents;
  disabled: boolean;
  onChange: (contents: DeployContents) => void;
}

/** Picks what to download for a robot. */
export function DeployContentsChoice({ value, disabled, onChange }: DeployContentsChoiceProps) {
  return (
    <fieldset className="deploy-choices" disabled={disabled}>
      <legend>What do you need?</legend>
      {CHOICES.map((choice) => (
        <label key={choice.contents} className="deploy-choice">
          <input
            type="radio"
            name="deploy-contents"
            checked={value === choice.contents}
            onChange={() => onChange(choice.contents)}
          />
          <strong>{choice.name}</strong>
          <span className="muted small">{choice.description}</span>
        </label>
      ))}
    </fieldset>
  );
}
