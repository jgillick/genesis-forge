import type { ReactNode } from "react";

interface InspectorSectionProps {
  doc: string;
  children: ReactNode;
}

/** What a part of the scene is, then its settings. */
export function InspectorSection({ doc, children }: InspectorSectionProps) {
  return (
    <div className="inspector-body">
      <p className="doc">{doc}</p>
      {children}
    </div>
  );
}
