// Writing your own MDP functions: a Python editor on a module next to the spec, which saves,
// reports the line an error is on, and tries a function on the robot as it's posed
import { completeFromList } from "@codemirror/autocomplete";
import { python, pythonLanguage } from "@codemirror/lang-python";
import { indentUnit } from "@codemirror/language";
import { lintGutter, setDiagnostics } from "@codemirror/lint";
import { EditorSelection, EditorState } from "@codemirror/state";
import { oneDark } from "@codemirror/theme-one-dark";
import { EditorView, keymap } from "@codemirror/view";
import { basicSetup } from "codemirror";
import { useEffect, useRef, useState } from "react";
import { api, ApiError, CodeProblem, CodeSave, errorMessage, SpecData, TryResult } from "./api";
import { classNames, CodeRequest, FUNCTION_KINDS, HINTS, withNewFunction } from "./templates";

interface CodeEditorProps {
  experimentId: string;
  request: CodeRequest;
  /** The spec as edited, which a try builds its environment from */
  spec: SpecData;
  /** The robot's pose in the builder, which a try puts it in */
  joints: Record<string, number> | null;
  /** The module was saved: the builder imports it and reads the catalog again */
  onSaved: (module: string) => void;
  onClose: () => void;
}

export default function CodeEditor({ experimentId, request, spec, joints, onSaved, onClose }: CodeEditorProps) {
  const { module } = request;
  const kind = FUNCTION_KINDS[request.category] ?? FUNCTION_KINDS.reward;
  const file = `${module}.py`;

  const host = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  // What's on disk, or null before the module is first saved
  const [saved, setSaved] = useState<string | null>(null);
  // Which version of the file that is, for the server to check before replacing it
  const revision = useRef<string | null>(null);
  const [source, setSource] = useState<string | null>(null);
  const [problem, setProblem] = useState<CodeProblem | null>(null);
  const [busy, setBusy] = useState<"saving" | "trying" | null>(null);
  const [result, setResult] = useState<TryResult | null>(null);
  const [picked, setPicked] = useState(request.fn?.slice(module.length + 1) ?? "");
  // What the editor opened with, so closing a new function you haven't touched doesn't ask
  const [opened, setOpened] = useState<string | null>(null);

  const classes = source === null ? [] : classNames(source);
  const current = classes.includes(picked) ? picked : (classes[classes.length - 1] ?? "");
  const dirty = source !== null && source !== saved;

  const showProblem = (next: CodeProblem | null) => {
    setProblem(next);
    const editor = view.current;
    if (!editor) return;
    const diagnostics = [];
    if (next?.line && next.line <= editor.state.doc.lines) {
      const line = editor.state.doc.line(next.line);
      diagnostics.push({ from: line.from, to: line.to, severity: "error" as const, message: next.message });
    }
    editor.dispatch(setDiagnostics(editor.state, diagnostics));
  };

  const goToLine = (n: number) => {
    const editor = view.current;
    if (!editor || n > editor.state.doc.lines) return;
    const line = editor.state.doc.line(n);
    editor.dispatch({ selection: { anchor: line.from }, scrollIntoView: true });
    editor.focus();
  };

  /**
   * Save the module over the version that was opened. If something else has changed the file since,
   * this asks before replacing it. Returns null if you'd rather not.
   */
  const saveOver = async (text: string, basedOn: string | null): Promise<CodeSave | null> => {
    try {
      return await api.saveCode(experimentId, module, text, basedOn);
    } catch (error) {
      const fileChanged = error instanceof ApiError && error.status === 409;
      if (!fileChanged) throw error;
      const current = await api.code(experimentId, module);
      const question = `${file} was changed by something else since you opened it. Replace it with your version?`;
      if (!window.confirm(question)) return null;
      return api.saveCode(experimentId, module, text, current.revision);
    }
  };

  /** Save the module; true if it imports without an error. */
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
    } catch (e) {
      showProblem({ message: errorMessage(e), line: null });
      return false;
    } finally {
      setBusy(null);
    }
  };
  // The editor's keymap is made once, so it calls the latest save through this
  const saveRef = useRef(save);
  saveRef.current = save;

  const tryIt = async () => {
    // Clear the last result, so it isn't read as the result of the new code
    setResult(null);
    if (!current || !(await save())) return;
    setBusy("trying");
    const name = `${module}.${current}`;
    const args = request.fn === name ? request.args : undefined;
    const imports = spec.imports ?? [];
    try {
      const reply = await api.tryFunction(
        experimentId,
        { ...spec, imports: imports.includes(module) ? imports : [...imports, module] },
        args && Object.keys(args).length ? { $fn: name, args } : { $fn: name },
        joints ?? {},
      );
      setResult(reply);
      if (!reply.ok && reply.stage === "function") showProblem(reply.error ?? null);
    } catch (e) {
      setResult({ ok: false, error: { message: errorMessage(e), line: null } });
    } finally {
      setBusy(null);
    }
  };

  const use = async () => {
    if (dirty && !(await save())) return;
    request.onUse?.(`${module}.${current}`);
    onClose();
  };

  const close = () => {
    if (dirty && source !== opened && !window.confirm(`Your changes to ${file} aren't saved. Close anyway?`)) return;
    onClose();
  };

  const insert = (text: string) => {
    const editor = view.current;
    if (!editor) return;
    editor.dispatch(editor.state.replaceSelection(text));
    editor.focus();
  };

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
          // The new class's name, selected, since naming it is the first thing to do
          const at = doc.lastIndexOf(`class ${added.name}(`) + "class ".length;
          selection = EditorSelection.single(at, at + added.name.length);
        }
        const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
        view.current = new EditorView({
          parent: host.current,
          doc,
          selection,
          extensions: [
            basicSetup,
            python(),
            // Python's own style, which the templates and most code are written in
            indentUnit.of("    "),
            EditorState.tabSize.of(4),
            pythonLanguage.data.of({ autocomplete: completeFromList(HINTS.map((h) => ({ ...h, type: "text" }))) }),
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
        if (selection) view.current.dispatch({ scrollIntoView: true });
        view.current.focus();
        setSaved(onDisk);
        setSource(doc);
        setOpened(doc);
      },
      (e) => setProblem({ message: errorMessage(e), line: null }),
    );
    return () => {
      cancelled = true;
      view.current?.destroy();
      view.current = null;
    };
    // Opened once per request
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Esc closes, but not while you're typing code, where it closes suggestions and is easily
  // pressed once too often
  const closeRef = useRef(close);
  closeRef.current = close;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if ((e.target as HTMLElement | null)?.closest?.(".cm-editor")) return;
      e.preventDefault();
      closeRef.current();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="modal-backdrop">
      <div className="modal code-editor" role="dialog" aria-label={`Editing ${file}`}>
        <header className="modal-head">
          <div className="code-title">
            <h3 className="mono">{file}</h3>
            <span className={`pill ${problem ? "bad" : dirty || saved === null ? "warn" : "ok"}`}>
              {busy === "saving" ? "Saving…" : problem ? "Has an error" : dirty || saved === null ? "Unsaved" : "Saved"}
            </span>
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
                  value={current}
                  onChange={(e) => setPicked(e.target.value)}
                  aria-label="Function to try"
                  disabled={!classes.length}
                >
                  {classes.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
                <button className="button" disabled={!current || busy !== null} onClick={tryIt}>
                  {busy === "trying" ? "Running…" : "Try it"}
                </button>
              </div>
              {problem && (
                <div className="code-problem">
                  <p className="bad">{problem.message}</p>
                  {problem.line && (
                    <button className="link-button" onClick={() => goToLine(problem.line!)}>
                      Go to line {problem.line}
                    </button>
                  )}
                </div>
              )}
              {result && <TryOutcome result={result} kind={request.category} />}
            </section>
            {request.onUse && (
              <section>
                <button className="button" disabled={!current || busy !== null} onClick={use}>
                  Use {current || "it"} here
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
                {HINTS.map((h) => (
                  <li key={h.label}>
                    <button onClick={() => insert(h.label)} title="Put it where the cursor is">
                      <code>{h.label}</code>
                      <span className="muted small">{h.detail}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          </aside>
        </div>
      </div>
    </div>
  );
}

/** What a try found, said for the kind of function it is. */
function TryOutcome({ result, kind }: { result: TryResult; kind: string }) {
  if (!result.ok) {
    return (
      <div className="try-outcome bad">
        {result.stage === "build" ? (
          <p>
            The environment couldn't be built, so the function wasn't run: <span className="mono">{result.error?.message}</span>
          </p>
        ) : (
          !result.error?.line && <p className="mono">{result.error?.message}</p>
        )}
        <Printed text={result.printed} />
      </div>
    );
  }
  if (result.robot) {
    const [x, y, z] = result.robot.pos.map((v) => v.toFixed(3));
    return (
      <div className="try-outcome ok">
        <p>
          It ran. The robot's base is now at ({x}, {y}, {z}).
        </p>
        <Printed text={result.printed} />
      </div>
    );
  }
  const shape = result.shape ?? [];
  // What the shape should be: rewards and terminations give a number per env, observations a row
  const expected = kind === "observation" ? 2 : 1;
  const wrongShape = (kind === "reward" || kind === "termination" || kind === "observation") && shape.length !== expected;
  return (
    <div className="try-outcome ok">
      <p className="try-value mono">{formatValue(result.value)}</p>
      {result.non_finite && <p className="warn small">It gave NaN or infinity, which would break training.</p>}
      {kind === "termination" && typeof result.value === "boolean" && (
        <p className="small">{result.value ? "The episode would end here." : "The episode would keep going."}</p>
      )}
      <p className="muted small">
        {result.dtype}, shape ({shape.join(", ")}{shape.length === 1 ? "," : ""}) with one environment
      </p>
      {wrongShape && (
        <p className="warn small">
          A {kind} should have shape {kind === "observation" ? "(num_envs, N)" : "(num_envs,)"}.
          {kind === "observation" && shape.length === 1 && " Index with [:, i:i+1] rather than [:, i] to keep the column."}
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

function formatValue(value: unknown): string {
  const round = (v: unknown) => (typeof v === "number" ? Number(v.toPrecision(4)).toString() : String(v));
  if (Array.isArray(value)) return `[${value.map(round).join(", ")}]`;
  return round(value);
}
