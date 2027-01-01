import { fireEvent, render } from "@testing-library/react";
import { useRef } from "react";
import { expect, it, vi } from "vitest";
import { useEscapeKey } from "./useBuilderShortcuts";

function Builder({ onEscape }: { onEscape: () => void }) {
  const root = useRef<HTMLDivElement>(null);
  useEscapeKey(root, onEscape);
  return <div ref={root} />;
}

it("leaves Esc alone while the runs are shown", () => {
  const onEscape = vi.fn();
  const { rerender } = render(
    <main hidden>
      <Builder onEscape={onEscape} />
    </main>,
  );
  fireEvent.keyDown(window, { key: "Escape" });
  expect(onEscape).not.toHaveBeenCalled();
  rerender(
    <main>
      <Builder onEscape={onEscape} />
    </main>,
  );
  fireEvent.keyDown(window, { key: "Escape" });
  expect(onEscape).toHaveBeenCalledOnce();
});
