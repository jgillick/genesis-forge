/** Turns off autofill on a form field. Password managers like 1Password otherwise offer to save what you type. */
export const NO_AUTOFILL = { autoComplete: "off", "data-1p-ignore": "", "data-lpignore": "true" } as const;
