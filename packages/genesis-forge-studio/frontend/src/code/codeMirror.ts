// The CodeMirror editor for a Python module, and what the page around it does to the editor
import { completeFromList } from "@codemirror/autocomplete";
import { python, pythonLanguage } from "@codemirror/lang-python";
import { indentUnit } from "@codemirror/language";
import { type Diagnostic, lintGutter, setDiagnostics } from "@codemirror/lint";
import { EditorState } from "@codemirror/state";
import type { EditorSelection } from "@codemirror/state";
import { oneDark } from "@codemirror/theme-one-dark";
import { EditorView, keymap } from "@codemirror/view";
import { basicSetup } from "codemirror";
import type { CodeProblem } from "../shared/api";
import { HINTS } from "./templates";

// Python code is indented by this many spaces, in the templates too
const INDENT_SPACES = 4;

interface EditorOptions {
  parent: HTMLElement;
  code: string;
  selection?: EditorSelection;
  /** The file's name, for screen readers */
  file: string;
  onChange: (code: string) => void;
  /** Called for ⌘S */
  onSave: () => void;
}

/** Makes the editor in `parent`, and focuses it. */
export function createEditor({ parent, code, selection, file, onChange, onSave }: EditorOptions): EditorView {
  const suggestions = completeFromList(HINTS.map((hint) => ({ ...hint, type: "text" })));
  const saveKey = {
    key: "Mod-s",
    preventDefault: true,
    run: () => {
      onSave();
      return true;
    },
  };
  const isDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const editor = new EditorView({
    parent,
    doc: code,
    selection,
    extensions: [
      basicSetup,
      python(),
      EditorView.contentAttributes.of({ "aria-label": `The code in ${file}` }),
      indentUnit.of(" ".repeat(INDENT_SPACES)),
      EditorState.tabSize.of(INDENT_SPACES),
      pythonLanguage.data.of({ autocomplete: suggestions }),
      lintGutter(),
      keymap.of([saveKey]),
      EditorView.updateListener.of((update) => {
        if (update.docChanged) onChange(update.state.doc.toString());
      }),
      ...(isDark ? [oneDark] : []),
    ],
  });
  // Don't let Esc close the dialog while you're typing code. Esc also closes suggestions there,
  // and it's easy to press it once too often.
  parent.addEventListener("keydown", (event) => {
    if (event.key === "Escape") event.preventDefault();
  });
  if (selection) editor.dispatch({ scrollIntoView: true });
  editor.focus();
  return editor;
}

/** Marks the line a problem is on. Null, or a problem without a line, clears the mark. */
export function markProblem(editor: EditorView, problem: CodeProblem | null) {
  const diagnostics: Diagnostic[] = [];
  if (problem?.line && problem.line <= editor.state.doc.lines) {
    const line = editor.state.doc.line(problem.line);
    diagnostics.push({ from: line.from, to: line.to, severity: "error", message: problem.message });
  }
  editor.dispatch(setDiagnostics(editor.state, diagnostics));
}

export function goToLine(editor: EditorView, lineNumber: number) {
  if (lineNumber > editor.state.doc.lines) return;
  const line = editor.state.doc.line(lineNumber);
  editor.dispatch({ selection: { anchor: line.from }, scrollIntoView: true });
  editor.focus();
}

/** Puts text where the cursor is. */
export function insertText(editor: EditorView, text: string) {
  editor.dispatch(editor.state.replaceSelection(text));
  editor.focus();
}
