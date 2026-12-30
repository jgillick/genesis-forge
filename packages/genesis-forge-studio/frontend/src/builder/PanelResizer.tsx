import { useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent, RefObject } from "react";

// How far an arrow key moves the edge, in pixels
const KEY_STEP = 20;

interface PanelResizerProps {
  panel: RefObject<HTMLElement>;
  /** Called with a width in pixels, or null for the default. The stylesheet keeps it within what fits. */
  onResize: (width: number | null) => void;
}

/** The edge between the panel and the robot. Drag it, or use the arrow keys, to give either one more room. */
export function PanelResizer({ panel, onResize }: PanelResizerProps) {
  // Measured, because the panel can be narrower than the width it was given
  const measure = () => Math.round(panel.current?.getBoundingClientRect().width ?? 0);
  const [shownWidth, setShownWidth] = useState(0);
  const drag = useRef<{ fromX: number; fromWidth: number; hasMoved: boolean } | null>(null);

  const start = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    // Keeps the drag going over the 3D view, which would turn the robot instead
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { fromX: event.clientX, fromWidth: measure(), hasMoved: false };
  };
  const move = (event: PointerEvent) => {
    if (!drag.current) return;
    drag.current.hasMoved = true;
    onResize(drag.current.fromWidth + event.clientX - drag.current.fromX);
  };
  const end = () => {
    const width = measure();
    // A drag can go past what fits, so keep the width it stopped at. A click changes nothing.
    if (drag.current?.hasMoved) onResize(width);
    drag.current = null;
    setShownWidth(width);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const direction = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!direction) return;
    event.preventDefault();
    onResize(measure() + direction * KEY_STEP);
  };

  return (
    // A separator that takes the focus is a control, but the rule only knows the static kind
    // eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions
    <div
      className="panel-resizer"
      role="separator"
      aria-orientation="vertical"
      aria-label="Panel width"
      aria-valuenow={shownWidth}
      tabIndex={0}
      title="Drag to resize. Double-click to reset."
      onFocus={() => setShownWidth(measure())}
      onPointerDown={start}
      onPointerMove={move}
      onLostPointerCapture={end}
      onDoubleClick={() => onResize(null)}
      onKeyDown={onKeyDown}
      onKeyUp={() => setShownWidth(measure())}
    />
  );
}
