/**
 * Turns off autofill on a form field, and the Mac's corrections. Password managers like 1Password otherwise
 * offer to save what you type, and a correction's bubble can take the next click.
 */
export const NO_AUTOFILL = {
  autoComplete: "off",
  autoCorrect: "off",
  autoCapitalize: "off",
  spellCheck: false,
  "data-1p-ignore": "",
  "data-lpignore": "true",
} as const;
