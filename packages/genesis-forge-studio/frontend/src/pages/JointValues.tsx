import { useState } from "react";
import { UseCurrentPose } from "../builder/UseCurrentPose";
import type { OpenManager } from "../builder/openManager";
import { JointInspector } from "./JointInspector";
import { JointTable } from "./JointTable";

interface JointValuesProps {
  open: OpenManager;
  onSelect: (joint: string | null) => void;
}

/**
 * The value each joint gets from a manager's settings, which are written for name patterns. It
 * repeats what the settings say, so it's closed until you ask for it or a joint is selected.
 */
export function JointValues({ open, onSelect }: JointValuesProps) {
  const [isOpen, setIsOpen] = useState(false);
  const { manager, item: joint } = open;
  const isShown = isOpen || joint !== null;
  const toggle = () => {
    if (joint) onSelect(null);
    setIsOpen(!isShown);
  };
  return (
    <div className="joint-values">
      <button className="more-settings" aria-expanded={isShown} onClick={toggle}>
        Values for each joint
      </button>
      {isShown && (
        <>
          <p className="doc">
            One setting can cover several joints. This is what each joint gets from the settings above. Click a joint to
            change it.
          </p>
          <JointTable open={open} onSelect={onSelect} />
          <UseCurrentPose managerId={manager.id} />
          {joint && <JointInspector manager={manager} joint={joint} onClose={() => onSelect(null)} />}
        </>
      )}
    </div>
  );
}
