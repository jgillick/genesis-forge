/** A group's heading. A narrow outline shows only the icon. */
export function OutlineHeading({ title, icon }: { title: string; icon: string }) {
  return (
    <div className="outline-heading">
      <span className="outline-icon" aria-hidden title={title}>
        {icon}
      </span>
      <span className="outline-heading-text">{title}</span>
    </div>
  );
}
