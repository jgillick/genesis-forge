// The URL hash records what's open. A reload opens the same page, and Back returns to the last
// place the user went.

// Whether the next change to the URL is somewhere the user went
let navigating = false;
// The hash last written. If the user cancels leaving through Back, the URL returns to this one.
let current = window.location.hash;

/**
 * Call this when the user goes somewhere, so that the next change to the URL gets its own history
 * entry, which Back returns to. Other changes replace the current entry, like when the runs load
 * and the newest one is shown. Otherwise Back would stop on each of them.
 */
export function navigate() {
  navigating = true;
  // For a click, React runs the effects that write the URL before this timer. If the click
  // changed nothing, this stops a later change from counting as the user's.
  setTimeout(() => {
    navigating = false;
  });
}

/** Put these params in the URL hash, as a new history entry if the user went somewhere. */
export function setHash(params: URLSearchParams) {
  const next = `#${params}`;
  const isSame = next === window.location.hash;
  // The browser reports a bare "#" as an empty hash
  const isStillEmpty = next === "#" && !window.location.hash;
  if (isSame || isStillEmpty) return;
  if (navigating) window.history.pushState(null, "", next);
  else window.history.replaceState(null, "", next);
  navigating = false;
  current = next;
}

/** Back or Forward changed the URL, and the page is about to show what it says. */
export function arrived() {
  current = window.location.hash;
}

/** The user cancelled Back or Forward, so put the page's own URL back, as the newest entry. */
export function stay() {
  window.history.pushState(null, "", current);
}

export const hashParams = () => new URLSearchParams(window.location.hash.slice(1));
