/** What's left on the page after quitting, when the browser won't let the page close itself. */
export function StoppedPage() {
  return (
    <div className="workspace-page">
      <div className="modal" role="status">
        <h2>The studio has quit</h2>
        <p className="muted">
          You can close this window. To open the studio again, use its icon in your apps, or run <code>gf-studio</code>.
        </p>
      </div>
    </div>
  );
}
