import { render } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import CodeEditor from "./CodeEditor";
import type { CodeRequest } from "./templates";
import { useCodeModule } from "./useCodeModule";
import type { CodeModule } from "./useCodeModule";

vi.mock("./useCodeModule");
vi.mock("./useTryFunction", () => ({ useTryFunction: () => ({ trying: false }) }));
vi.mock("./StatusPill", () => ({ StatusPill: () => null }));
vi.mock("./TryPanel", () => ({ TryPanel: () => null }));
vi.mock("./WritingHelp", () => ({ WritingHelp: () => null }));

it("says when leaving would lose code, until the code is saved or the editor closes", () => {
  const onUnsavedChange = vi.fn();
  const editor = (hasUnsavedWork: boolean) => {
    vi.mocked(useCodeModule).mockReturnValue({ file: "my_rewards.py", hasUnsavedWork } as CodeModule);
    const request = { module: "my_rewards" } as CodeRequest;
    return <CodeEditor request={request} onSaved={vi.fn()} onUnsavedChange={onUnsavedChange} onClose={vi.fn()} />;
  };
  const { rerender, unmount } = render(editor(true));
  expect(onUnsavedChange).toHaveBeenLastCalledWith(true);
  rerender(editor(false));
  expect(onUnsavedChange).toHaveBeenLastCalledWith(false);
  rerender(editor(true));
  unmount();
  expect(onUnsavedChange).toHaveBeenLastCalledWith(false);
});
