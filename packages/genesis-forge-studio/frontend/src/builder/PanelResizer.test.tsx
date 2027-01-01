import { fireEvent, render, screen } from "@testing-library/react";
import { useRef } from "react";
import { beforeEach, expect, it, vi } from "vitest";
import { PanelResizer } from "./PanelResizer";
import { usePanelWidth } from "./usePanelWidth";

const DEFAULT_WIDTH = 500;

function Panel() {
  const [width, setWidth] = usePanelWidth();
  const panel = useRef<HTMLElement>(null);
  return (
    <>
      <main
        ref={(element) => {
          // jsdom has no layout, so give the panel the width that the stylesheet would
          if (element) element.getBoundingClientRect = () => new DOMRect(0, 0, width ?? DEFAULT_WIDTH, 100);
          (panel as { current: HTMLElement | null }).current = element;
        }}
      >
        {width ?? "default"}
      </main>
      <PanelResizer panel={panel} onResize={setWidth} />
    </>
  );
}
const shownWidth = () => screen.getByRole("main").textContent;

beforeEach(() => {
  localStorage.clear();
  Element.prototype.setPointerCapture = () => {};
});

it("follows a drag until you let go, and remembers the width", () => {
  const { unmount } = render(<Panel />);
  const edge = screen.getByRole("separator");
  fireEvent(edge, new MouseEvent("pointerdown", { bubbles: true, clientX: 600 }));
  fireEvent(edge, new MouseEvent("pointermove", { bubbles: true, clientX: 650 }));
  expect(shownWidth()).toBe("550");
  fireEvent(edge, new MouseEvent("lostpointercapture", { bubbles: true }));
  fireEvent(edge, new MouseEvent("pointermove", { bubbles: true, clientX: 700 }));
  expect(shownWidth()).toBe("550");

  unmount();
  render(<Panel />);
  expect(shownWidth()).toBe("550");
});

it("moves with the arrow keys, and resets with a double click", () => {
  render(<Panel />);
  const edge = screen.getByRole("separator");
  fireEvent.keyDown(edge, { key: "ArrowLeft" });
  expect(shownWidth()).toBe("480");
  fireEvent.doubleClick(edge);
  expect(shownWidth()).toBe("default");
});

it("keeps a width that fits when you drag past the widest", () => {
  const onResize = vi.fn();
  const atItsWidest = { getBoundingClientRect: () => new DOMRect(0, 0, 700, 100) } as HTMLElement;
  render(<PanelResizer panel={{ current: atItsWidest }} onResize={onResize} />);
  const edge = screen.getByRole("separator");
  fireEvent(edge, new MouseEvent("pointerdown", { bubbles: true, clientX: 700 }));
  fireEvent(edge, new MouseEvent("pointermove", { bubbles: true, clientX: 900 }));
  fireEvent(edge, new MouseEvent("lostpointercapture", { bubbles: true }));
  expect(onResize).toHaveBeenLastCalledWith(700);
});
