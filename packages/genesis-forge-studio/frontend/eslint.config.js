import js from "@eslint/js";
import prettier from "eslint-config-prettier";
import jsxA11y from "eslint-plugin-jsx-a11y";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";
import tseslint from "typescript-eslint";

const CALL_IN_IF = "Give the result a name on the line above, so the condition reads as a statement.";

export default tseslint.config(
  { ignores: ["node_modules"] },
  js.configs.recommended,
  tseslint.configs.recommended,
  jsxA11y.flatConfigs.recommended,
  {
    files: ["src/**/*.{ts,tsx}"],
    languageOptions: { globals: globals.browser },
    linterOptions: { reportUnusedDisableDirectives: "error" },
    plugins: { "react-hooks": reactHooks },
    rules: {
      "react-hooks/rules-of-hooks": "error",
      "react-hooks/exhaustive-deps": "error",
      // A name that starts with _ is one left out on purpose, like { [key]: _, ...rest }
      "@typescript-eslint/no-unused-vars": ["error", { argsIgnorePattern: "^_", varsIgnorePattern: "^_" }],
      // Names say what they hold. The exceptions are coordinates, a value left out, and a type
      // that can be anything.
      "id-length": ["error", { min: 2, exceptions: ["x", "y", "z", "w", "_", "T"], properties: "never" }],
      "no-nested-ternary": "error",
      "no-restricted-syntax": [
        "error",
        { selector: "IfStatement > CallExpression.test", message: CALL_IN_IF },
        { selector: "IfStatement > .test CallExpression", message: CALL_IN_IF },
      ],
      // A panel you've just opened puts the focus in its first field
      "jsx-a11y/no-autofocus": "off",
      // A region that scrolls needs the focus, so that the keys can scroll it.
      // So does an edge you can drag, so that the keys can move it.
      "jsx-a11y/no-noninteractive-tabindex": ["error", { roles: ["region", "tabpanel", "separator"], tags: [] }],
    },
  },
  // Prettier formats the code, so ESLint leaves that alone
  prettier,
);
