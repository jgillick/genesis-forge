import type { ReactNode } from "react";

interface InspectorSectionProps {
  title: string;
  doc: string;
  children: ReactNode;
}

/** The heading every part of the scene's settings starts with, then the settings. */
export function InspectorSection({ title, doc, children }: InspectorSectionProps) {
  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">scene</span>
        <h2>{title}</h2>
        <p className="doc">{doc}</p>
      </header>
      {children}
    </div>
  );
}
