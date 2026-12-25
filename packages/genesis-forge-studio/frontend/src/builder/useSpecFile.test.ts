import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api, ApiError } from "../shared/api";
import type { SpecData } from "../shared/api";
import { testSpec } from "../shared/testSpec";
import { useSpecFile } from "./useSpecFile";
import { useSpecHistory } from "./useSpecHistory";

// The file on the server, which the mocked api below reads and writes
let file: { spec: SpecData; revision: string };

const specNamed = (name: string): SpecData => ({ ...testSpec(), name });
const changeOnDisk = (name: string) => {
  file = { spec: specNamed(name), revision: `revision of ${name}` };
};

beforeEach(() => {
  changeOnDisk("walk");
  vi.spyOn(api, "spec").mockImplementation(async () => ({ path: "walk.json", ...structuredClone(file) }));
  vi.spyOn(api, "saveSpec").mockImplementation(async (_experiment, spec, basedOn) => {
    if (basedOn !== file.revision) throw new ApiError("walk.json was changed since you opened it", 409);
    changeOnDisk(spec.name);
    return { errors: [], revision: file.revision };
  });
});

async function openFile() {
  const ignore = () => {};
  const { result } = renderHook(() => {
    const history = useSpecHistory();
    const { spec, specRef, reset, edit } = history;
    const saved = useSpecFile({ experimentId: "a", spec, specRef, reset, edit, onSaved: ignore, onReplaced: ignore });
    return { ...history, ...saved };
  });
  await waitFor(() => expect(result.current.spec?.name).toBe("walk"));
  const rename = (name: string) =>
    act(() => {
      result.current.edit((draft) => {
        draft.name = name;
      });
    });
  // The hook compares the file with the spec when the window gets the focus
  const checkDisk = () =>
    act(async () => {
      window.dispatchEvent(new Event("focus"));
    });
  return { result, rename, checkDisk };
}

describe("saving", () => {
  it("writes the edits to the file", async () => {
    const { result, rename } = await openFile();
    rename("run");
    expect(result.current.dirty).toBe(true);
    await act(() => result.current.save());
    expect(file.spec.name).toBe("run");
    expect(result.current.dirty).toBe(false);
  });

  it("asks which version to keep when the file changed in the meantime", async () => {
    const { result, rename } = await openFile();
    rename("mine");
    changeOnDisk("theirs");
    await act(() => result.current.save());
    expect(file.spec.name).toBe("theirs");
    expect(result.current.conflict?.spec.name).toBe("theirs");
    expect(result.current.saveError).toBeNull();

    act(() => result.current.keepMine(result.current.conflict!));
    await act(() => result.current.save());
    expect(file.spec.name).toBe("mine");
  });

  it("says why it couldn't, and keeps the edits", async () => {
    const { result, rename } = await openFile();
    rename("run");
    vi.mocked(api.saveSpec).mockRejectedValueOnce(new Error("the disk is full"));
    await act(() => result.current.save());
    expect(result.current.saveError).toBe("the disk is full");
    expect(result.current.spec?.name).toBe("run");
    expect(result.current.dirty).toBe(true);
  });
});

describe("a change made to the file by something else", () => {
  it("is shown when there are no edits to lose, and can be undone", async () => {
    const { result, checkDisk } = await openFile();
    changeOnDisk("theirs");
    await checkDisk();
    expect(result.current.spec?.name).toBe("theirs");
    expect(result.current.dirty).toBe(false);
    act(() => result.current.undo());
    expect(result.current.spec?.name).toBe("walk");
  });

  it("is asked about when there are", async () => {
    const { result, rename, checkDisk } = await openFile();
    rename("mine");
    changeOnDisk("theirs");
    await checkDisk();
    expect(result.current.spec?.name).toBe("mine");
    act(() => result.current.takeFileVersion(result.current.conflict!));
    expect(result.current.spec?.name).toBe("theirs");
    expect(result.current.conflict).toBeNull();
  });

  it("is ignored when it was read before the last save", async () => {
    const { result, rename } = await openFile();
    // The server answers this disk check only after the save below
    let answerCheck = () => {};
    const fileBeforeSave = { path: "walk.json", ...structuredClone(file), revision: "older" };
    vi.mocked(api.spec).mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          answerCheck = () => resolve(fileBeforeSave);
        }),
    );
    act(() => {
      window.dispatchEvent(new Event("focus"));
    });
    rename("run");
    await act(() => result.current.save());
    await act(async () => answerCheck());
    expect(result.current.spec?.name).toBe("run");
    expect(result.current.dirty).toBe(false);
  });

  it("is noticed when the file is gone", async () => {
    const { result, checkDisk } = await openFile();
    vi.mocked(api.spec).mockRejectedValueOnce(new ApiError("no experiment 'a'", 404));
    await checkDisk();
    expect(result.current.missing).toBe(true);
  });
});
