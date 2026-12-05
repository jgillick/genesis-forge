// Where you are lives in the URL hash, so a reload opens the same page, and Back returns to the
// last place you went

let navigating = false;
// The hash last written, to go back to when leaving through Back is cancelled
let current = window.location.hash;

/**
 * Say that the next change to the URL is somewhere the user went, so it gets a history entry of
 * its own that Back returns from. Changes nobody asked for, like the newest run being shown
 * once runs load, replace the entry instead, or Back would stop on each of them.
 */
export function navigate() {
  navigating = true;
  // React runs the effects that write the URL before this, for a click; a click that changes
  // nothing mustn't leave the next change marked
  setTimeout(() => (navigating = false));
}

/** Put these params in the URL hash, as a new history entry if the user went somewhere. */
export function setHash(params: URLSearchParams) {
  const next = `#${params}`;
  if (next === window.location.hash || (next === "#" && !window.location.hash)) return;
  if (navigating) window.history.pushState(null, "", next);
  else window.history.replaceState(null, "", next);
  navigating = false;
  current = next;
}

/** Back or Forward went to the URL now shown, which the page is about to show too. */
export const arrived = () => (current = window.location.hash);

/** Back or Forward was cancelled: put the page's URL back, as the newest entry. */
export const stay = () => window.history.pushState(null, "", current);

export const hashParams = () => new URLSearchParams(window.location.hash.slice(1));
