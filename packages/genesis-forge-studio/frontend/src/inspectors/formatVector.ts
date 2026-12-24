/** A position as text, in metres to the millimetre. */
export const formatVector = (values: number[]) => values.map((value) => value.toFixed(3)).join(", ");
