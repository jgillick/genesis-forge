import { useLayoutEffect, useRef } from "react";

/**
 * Tells the styles how tall a section's heading is. The heading stays at the top while the section
 * scrolls, and the open row stays right below it. Its height changes when its buttons wrap.
 *
 * @returns The ref for the section. Its heading has to come first in it.
 */
export function usePinnedHeading() {
  const section = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    const element = section.current;
    const heading = element?.firstElementChild;
    if (!heading) return;
    const measure = () => element.style.setProperty("--heading-height", `${heading.getBoundingClientRect().height}px`);
    const observer = new ResizeObserver(measure);
    observer.observe(heading);
    return () => observer.disconnect();
  }, []);
  return section;
}
