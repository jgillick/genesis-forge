// The module open in the code editor: loading it, editing it and saving it
import { EditorSelection } from "@codemirror/state";
import type { EditorView } from "@codemirror/view";
import { useEffect, useRef, useState } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { api, ApiError, errorMessage } from "../shared/api";
import type { CodeProblem, CodeSave } from "../shared/api";
import { createEditor, goToLine, insertText, markProblem } from "./codeMirror";
import { classNames, functionKindOf, withNewFunction } from "./templates";
import type { CodeRequest } from "./templates";

// The server's status for a save over a file that something else has changed
const HTTP_CONFLICT = 409;

/** `onSaved` is called after a save, so the builder can import the module and read the catalog again. */
export function useCodeModule(request: CodeRequest, onSaved: (module: string) => void) {
  const { experimentId } = useBuilder();
  const { module } = request;
  const file = `${module}.py`;

  // The element the editor goes in
  const host = useRef<HTMLDivElement>(null);
  const editorRef = useRef<EditorView | null>(null);
  // The code in the file, or null if the module has no file yet
  const [saved, setSaved] = useState<string | null>(null);
  // The version of the file. The server checks it before a save replaces the file.
  const revision = useRef<string | null>(null);
  // The code in the editor, or null until the module is loaded
  const [source, setSource] = useState<string | null>(null);
  const [problem, setProblem] = useState<CodeProblem | null>(null);
  const [saving, setSaving] = useState(false);
  // The class picked in the "Function to try" list
  const [picked, setPicked] = useState(request.fn?.slice(module.length + 1) ?? "");
  // The code the editor opened with. If you haven't changed it, closing the editor doesn't ask.
  const [opened, setOpened] = useState<string | null>(null);

  const classes = source === null ? [] : classNames(source);
  // If the picked class was renamed or removed, use the last one in the module
  const className = classes.includes(picked) ? picked : (classes[classes.length - 1] ?? "");
  const dirty = source !== null && source !== saved;

  /** Show a problem beside the editor, and mark its line. Null clears the last one. */
  const showProblem = (next: CodeProblem | null) => {
    setProblem(next);
    if (editorRef.current) markProblem(editorRef.current, next);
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
    const text = editorRef.current?.state.doc.toString();
    if (text === undefined) return false;
    setSaving(true);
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
      setSaving(false);
    }
  };
  // The editor's keymap is only made once, so it calls the latest save through a ref
  const saveRef = useRef(save);
  saveRef.current = save;

  // Load the module and make the editor on it
  useEffect(() => {
    let cancelled = false;
    api.code(experimentId, module).then(
      ({ source: onDisk, revision: openedRevision }) => {
        if (cancelled || !host.current) return;
        revision.current = openedRevision;
        let code = onDisk ?? "";
        let selection: EditorSelection | undefined;
        if (request.create) {
          const added = withNewFunction(onDisk, functionKindOf(request.category));
          code = added.source;
          setPicked(added.name);
          // Select the new class's name, because naming it is the first thing to do
          const nameStart = code.lastIndexOf(`class ${added.name}(`) + "class ".length;
          selection = EditorSelection.single(nameStart, nameStart + added.name.length);
        }
        editorRef.current = createEditor({
          parent: host.current,
          code,
          selection,
          file,
          onChange: setSource,
          onSave: () => saveRef.current(),
        });
        setSaved(onDisk);
        setSource(code);
        setOpened(code);
      },
      (error) => setProblem({ message: errorMessage(error), line: null }),
    );
    return () => {
      cancelled = true;
      editorRef.current?.destroy();
      editorRef.current = null;
    };
    // The builder makes a new editor for each request, so this only runs once
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return {
    module,
    file,
    host,
    problem,
    showProblem,
    saving,
    save,
    dirty,
    /** Whether the module has never been saved */
    isNew: saved === null,
    /** Whether closing the editor would lose something you wrote */
    hasUnsavedWork: dirty && source !== opened,
    classes,
    className,
    /** The picked class with its module, like "my_rewards.new_reward" */
    fullName: `${module}.${className}`,
    pickClass: setPicked,
    goToLine: (lineNumber: number) => editorRef.current && goToLine(editorRef.current, lineNumber),
    insert: (text: string) => editorRef.current && insertText(editorRef.current, text),
  };
}

export type CodeModule = ReturnType<typeof useCodeModule>;
