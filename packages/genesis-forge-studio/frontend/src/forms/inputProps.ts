/** The props of an input for one value. */
export interface InputProps {
  value: unknown;
  onChange: (value: unknown) => void;
  /** The accessible name, for an input outside a labelled row */
  label?: string;
}
