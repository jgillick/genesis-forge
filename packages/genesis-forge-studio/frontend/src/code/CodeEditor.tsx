// Where you write your own MDP functions: a Python editor for a module next to the spec. It saves
// the module, shows the line an error is on, and can run a function on the robot as you've posed it.
import { completeFromList } from "@codemirror/autocomplete";
import { python, pythonLanguage } from "@codemirror/lang-python";
import { indentUnit } from "@codemirror/language";
import { type Diagnostic, lintGutter, setDiagnostics } from "@codemirror/lint";
import { EditorSelection, EditorState } from "@codemirror/state";
import { oneDark } from "@codemirror/theme-one-dark";
import { EditorView, keymap } from "@codemirror/view";
import { basicSetup } from "codemirror";
import { useEffect, useRef, useState } from "react";
import { api, ApiError, errorMessage } from "../shared/api";
import type { CodeProblem, CodeSave, SpecData, TryResult } from "../shared/api";
import { Dialog } from "../shared/Dialog";
import { classNames, FUNCTION_KINDS, HINTS, withNewFunction } from "./templates";
import type { CodeRequest } from "./templates";

// The server's status for a save over a file that something else has changed
const HTTP_CONFLICT = 409;
// Python code is indented by this many spaces, in the templates too
const INDENT_SPACES = 4;
// How many digits a tried function's value is shown with
const VALUE_DIGITS = 4;
// How many decimals the robot's position is shown with: a millimetre
const POSITION_DECIMALS = 3;

interface CodeEditorProps {
  experimentId: string;
  request: CodeRequest;
  /** The spec with its unsaved edits. Trying a function builds this spec's environment. */
  spec: SpecData;
  /** The joint positions set in the builder. Trying a function puts the robot in this pose. */
  joints: Record<string, number> | null;
  /** Called after a save, so the builder can import the module and read the catalog again */
  onSaved: (module: string) => void;
  onClose: () => void;
}

export default function CodeEditor({ experimentId, request, spec, joints, onSaved, onClose }: CodeEditorProps) {
  const { module } = request;
  const kind = FUNCTION_KINDS[request.category] ?? FUNCTION_KINDS.reward;
  const file = `${module}.py`;

  const host = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  // The code in the file, or null if the module has no file yet
  const [saved, setSaved] = useState<string | null>(null);
  // The version of the file. The server checks it before a save replaces the file.
  const revision = useRef<string | null>(null);
  // The code in the editor, or null until the module is loaded
  const [source, setSource] = useState<string | null>(null);
  const [problem, setProblem] = useState<CodeProblem | null>(null);
  const [busy, setBusy] = useState<"saving" | "trying" | null>(null);
  const [result, setResult] = useState<TryResult | null>(null);
  // The class picked in the "Function to try" list
  const [picked, setPicked] = useState(request.fn?.slice(module.length + 1) ?? "");
  // The code the editor opened with. If you haven't changed it, closing the editor doesn't ask.
  const [opened, setOpened] = useState<string | null>(null);

  const classes = source === null ? [] : classNames(source);
  // If the picked class was renamed or removed, use the last one in the module
  const className = classes.includes(picked) ? picked : (classes[classes.length - 1] ?? "");
  const fullName = `${module}.${className}`;
  const dirty = source !== null && source !== saved;
  const unsaved = dirty || saved === null;

  let statusColor = "ok";
  if (unsaved) statusColor = "warn";
  if (problem) statusColor = "bad";

  let statusText = "Saved";
  if (unsaved) statusText = "Unsaved";
  if (problem) statusText = "Has an error";
  if (busy === "saving") statusText = "Saving…";

  /** Show a problem beside the editor, and mark its line. Null clears the last one. */
  const showProblem = (next: CodeProblem | null) => {
    setProblem(next);
    const editor = view.current;
    if (!editor) return;
    const diagnostics: Diagnostic[] = [];
    if (next?.line && next.line <= editor.state.doc.lines) {
      const line = editor.state.doc.line(next.line);
      diagnostics.push({ from: line.from, to: line.to, severity: "error", message: next.message });
    }
    editor.dispatch(setDiagnostics(editor.state, diagnostics));
  };

  const goToLine = (lineNumber: number) => {
    const editor = view.current;
    if (!editor || lineNumber > editor.state.doc.lines) return;
    const line = editor.state.doc.line(lineNumber);
    editor.dispatch({ selection: { anchor: line.from }, scrollIntoView: true });
    editor.focus();
  };

  /**
   * Save the module over the version that was opened. If something else has changed the file since,
   * ask before replacing it. Returns null if you say no.
   */
  const saveOver = async (text: string, basedOn: string | null): Promise<CodeSave | null> => {
    try {
      return await api.saveCode(experimentId, module, text, basedOn);
    } catch (error) {
      const fileChanged = error instanceof ApiError && error.status === HTTP_CONFLICT;
      if (!fileChanged) throw error;
      const newest = await api.code(experimentId, module);
      const question = `${file} was changed by something else since you opened it. Replace it with your version?`;
      const replaceIt = window.confirm(question);
      if (!replaceIt) return null;
      return api.saveCode(experimentId, module, text, newest.revision);
    }
  };

  /** Save the module. Resolves to true if it was saved and imports without an error. */
  const save = async (): Promise<boolean> => {
    const text = view.current?.state.doc.toString();
    if (text === undefined) return false;
    setBusy("saving");
    try {
      const reply = await saveOver(text, revision.current);
      if (!reply) return false;
      revision.current = reply.revision;
      setSaved(text);
      showProblem(reply.error);
      onSaved(module);
      return reply.error === null;
    } catch (error) {
      showProblem({ message: errorMessage(error), line: null });
      return false;
    } finally {
      setBusy(null);
    }
  };
  // The editor's keymap is only made once, so it calls the latest save through a ref
  const saveRef = useRef(save);
  saveRef.current = save;

  /** Save the module, then run the picked function on the robot. */
  const tryIt = async () => {
    // Clear the last result, so it isn't read as the result of the new code
    setResult(null);
    if (!className) return;
    const didSave = await save();
    if (!didSave) return;
    setBusy("trying");
    // The field's arguments only fit the function the field has
    const args = request.fn === fullName ? (request.args ?? {}) : {};
    const hasArgs = Object.keys(args).length > 0;
    const imports = spec.imports ?? [];
    const allImports = imports.includes(module) ? imports : [...imports, module];
    try {
      const reply = await api.tryFunction(
        experimentId,
        { ...spec, imports: allImports },
        hasArgs ? { $fn: fullName, args } : { $fn: fullName },
        joints ?? {},
      );
      setResult(reply);
      if (!reply.ok && reply.stage === "function") showProblem(reply.error ?? null);
    } catch (error) {
      setResult({ ok: false, error: { message: errorMessage(error), line: null } });
    } finally {
      setBusy(null);
    }
  };

  /** Put the picked function in the field that opened the editor. */
  const use = async () => {
    if (dirty) {
      const didSave = await save();
      if (!didSave) return;
    }
    request.onUse?.(fullName);
    onClose();
  };

  const close = () => {
    const hasUnsavedChanges = dirty && source !== opened;
    if (hasUnsavedChanges) {
      const closeAnyway = window.confirm(`Your changes to ${file} aren't saved. Close anyway?`);
      if (!closeAnyway) return;
    }
    onClose();
  };

  /** Put text where the cursor is. */
  const insert = (text: string) => {
    const editor = view.current;
    if (!editor) return;
    editor.dispatch(editor.state.replaceSelection(text));
    editor.focus();
  };

  // Load the module and make the editor on it
  useEffect(() => {
    let cancelled = false;
    api.code(experimentId, module).then(
      ({ source: onDisk, revision: openedRevision }) => {
        if (cancelled || !host.current) return;
        revision.current = openedRevision;
        let doc = onDisk ?? "";
        let selection: EditorSelection | undefined;
        if (request.create) {
          const added = withNewFunction(onDisk, kind);
          doc = added.source;
          setPicked(added.name);
          // Select the new class's name, because naming it is the first thing to do
          const nameStart = doc.lastIndexOf(`class ${added.name}(`) + "class ".length;
          selection = EditorSelection.single(nameStart, nameStart + added.name.length);
        }
        const suggestions = completeFromList(HINTS.map((hint) => ({ ...hint, type: "text" })));
        const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
        view.current = new EditorView({
          parent: host.current,
          doc,
          selection,
          extensions: [
            basicSetup,
            python(),
            EditorView.contentAttributes.of({ "aria-label": `The code in ${file}` }),
            indentUnit.of(" ".repeat(INDENT_SPACES)),
            EditorState.tabSize.of(INDENT_SPACES),
            pythonLanguage.data.of({ autocomplete: suggestions }),
            lintGutter(),
            keymap.of([
              {
                key: "Mod-s",
                preventDefault: true,
                run: () => {
                  saveRef.current();
                  return true;
                },
              },
            ]),
            EditorView.updateListener.of((update) => {
              if (update.docChanged) setSource(update.state.doc.toString());
            }),
            ...(dark ? [oneDark] : []),
          ],
        });
        // Don't let Esc close the dialog while you're typing code. Esc also closes suggestions there,
        // and it's easy to press it once too often.
        host.current.addEventListener("keydown", (event) => {
          if (event.key === "Escape") event.preventDefault();
        });
        if (selection) view.current.dispatch({ scrollIntoView: true });
        view.current.focus();
        setSaved(onDisk);
        setSource(doc);
        setOpened(doc);
      },
      (error) => setProblem({ message: errorMessage(error), line: null }),
    );
    return () => {
      cancelled = true;
      view.current?.destroy();
      view.current = null;
    };
    // The builder makes a new editor for each request, so this only runs once
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const problemLine = problem?.line;

  return (
    <Dialog label={`Editing ${file}`} className="code-editor" onClose={close}>
      <header className="modal-head">
        <div className="code-title">
          <h3 className="mono">{file}</h3>
          <span className={`pill ${statusColor}`}>{statusText}</span>
        </div>
        <div className="code-actions">
          <button className="button secondary" disabled={busy !== null} onClick={() => save()} title="Save (⌘S)">
            Save
          </button>
          <button className="icon-button" aria-label="Close" onClick={close}>
            ×
          </button>
        </div>
      </header>
      <div className="code-body">
        <div className="code-host" ref={host} />
        <aside className="code-side">
          <section>
            <h4>Try it</h4>
            <p className="muted small">
              Runs it on the robot as it's posed in the Robot panel, standing still. The first try builds the
              environment, which takes a few seconds.
            </p>
            <div className="try-row">
              <select
                className="input mono"
                value={className}
                onChange={(event) => setPicked(event.target.value)}
                aria-label="Function to try"
                disabled={!classes.length}
              >
                {classes.map((name) => (
                  <option key={name}>{name}</option>
                ))}
              </select>
              <button className="button" disabled={!className || busy !== null} onClick={tryIt}>
                {busy === "trying" ? "Running…" : "Try it"}
              </button>
            </div>
            {problem && (
              <div className="code-problem">
                <p className="bad">{problem.message}</p>
                {problemLine && (
                  <button className="link-button" onClick={() => goToLine(problemLine)}>
                    Go to line {problemLine}
                  </button>
                )}
              </div>
            )}
            {result && <TryOutcome result={result} category={request.category} />}
          </section>
          {request.onUse && (
            <section>
              <button className="button" disabled={!className || busy !== null} onClick={use}>
                Use {className || "it"} here
              </button>
            </section>
          )}
          <section>
            <h4>Writing a {kind.noun}</h4>
            <p className="small">{kind.returns}</p>
            <p className="muted small">
              <code>env</code> is the whole environment: <code>env.robot</code> is the robot. Each value has one row per
              environment, since thousands train at once.
            </p>
            <ul className="hints">
              {HINTS.map((hint) => (
                <li key={hint.label}>
                  <button onClick={() => insert(hint.label)} title="Put it where the cursor is">
                    <code>{hint.label}</code>
                    <span className="muted small">{hint.detail}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        </aside>
      </div>
    </Dialog>
  );
}

/** What happened when a function was tried: an error, where the robot ended up, or the value it gave. */
function TryOutcome({ result, category }: { result: TryResult; category: string }) {
  if (!result.ok) return <FailedTry result={result} />;
  if (result.robot) {
    const [x, y, z] = result.robot.pos.map((coordinate) => coordinate.toFixed(POSITION_DECIMALS));
    return (
      <div className="try-outcome ok">
        <p>
          It ran. The robot's base is now at ({x}, {y}, {z}).
        </p>
        <Printed text={result.printed} />
      </div>
    );
  }
  return <ReturnedValue result={result} category={category} />;
}

function FailedTry({ result }: { result: TryResult }) {
  const message = result.error?.message;
  const environmentFailed = result.stage === "build";
  // An error with a line is shown above already, with a button that goes to the line
  const showMessage = !environmentFailed && !result.error?.line;
  return (
    <div className="try-outcome bad">
      {environmentFailed && (
        <p>
          The environment couldn't be built, so the function wasn't run: <span className="mono">{message}</span>
        </p>
      )}
      {showMessage && <p className="mono">{message}</p>}
      <Printed text={result.printed} />
    </div>
  );
}

/** The value a function returned, with warnings if training couldn't use it. */
function ReturnedValue({ result, category }: { result: TryResult; category: string }) {
  const shape = result.shape ?? [];
  // Rewards and terminations give one number per environment. Observations give a row of them.
  const isObservation = category === "observation";
  const givesNumber = category === "reward" || category === "termination";
  const expectedDimensions = isObservation ? 2 : 1;
  const wrongShape = (isObservation || givesNumber) && shape.length !== expectedDimensions;
  const lostColumn = isObservation && shape.length === 1;
  return (
    <div className="try-outcome ok">
      <p className="try-value mono">{formatValue(result.value)}</p>
      {result.non_finite && <p className="warn small">It gave NaN or infinity, which would break training.</p>}
      {category === "termination" && typeof result.value === "boolean" && (
        <p className="small">{result.value ? "The episode would end here." : "The episode would keep going."}</p>
      )}
      <p className="muted small">
        {result.dtype}, shape {formatShape(shape)} with one environment
      </p>
      {wrongShape && (
        <p className="warn small">
          A {category} should have shape {isObservation ? "(num_envs, N)" : "(num_envs,)"}.
          {lostColumn && " Index with [:, i:i+1] rather than [:, i] to keep the column."}
        </p>
      )}
      <Printed text={result.printed} />
    </div>
  );
}

function Printed({ text }: { text?: string }) {
  if (!text) return null;
  return (
    <>
      <p className="muted small">It printed:</p>
      <pre className="printed">{text}</pre>
    </>
  );
}

/** A shape the way Python writes a tuple, like "(1, 3)" or "(1,)". */
function formatShape(shape: number[]): string {
  const sizes = shape.join(", ");
  return shape.length === 1 ? `(${sizes},)` : `(${sizes})`;
}

function formatValue(value: unknown): string {
  const formatOne = (single: unknown) =>
    typeof single === "number" ? Number(single.toPrecision(VALUE_DIGITS)).toString() : String(single);
  return Array.isArray(value) ? `[${value.map(formatOne).join(", ")}]` : formatOne(value);
}
