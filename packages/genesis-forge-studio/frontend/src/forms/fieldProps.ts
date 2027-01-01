import type { Schema } from "../shared/api";

export interface FieldProps {
  schema: Schema;
  value: unknown;
  onChange: (value: unknown) => void;
  /** Where the server reports this value's problems, like "managers[2] (actions).scale" */
  path: string;
}

/** The props of a field that takes one part of the schema, or nothing from it */
export type PartFieldProps = Omit<FieldProps, "schema">;

/** Whether None is a choice of its own, because removing the value gives a different default. */
export interface NoneChoice {
  offerNone?: boolean;
}
