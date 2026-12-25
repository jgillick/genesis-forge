import { Problems } from "../forms/Problems";
import { ImportedModules } from "./ImportedModules";
import { InspectorSection } from "./InspectorSection";
import { OwnModules } from "./OwnModules";

/**
 * Your own code. The studio writes and imports the modules next to the spec itself. Modules from
 * elsewhere, like a package of your own, are imported by name.
 */
export function YourCode() {
  return (
    <InspectorSection
      title="Your code"
      doc="Rewards, observations and other functions of your own, and managers. Once a module is imported, what's in it can be picked like the built-in ones."
    >
      <h4>Next to the spec</h4>
      <OwnModules />

      <h4>From elsewhere</h4>
      <ImportedModules />
      <Problems path="imports" />
    </InspectorSection>
  );
}
