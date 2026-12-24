import { hasJointPage } from "../inspectors/hasJointPage";
import { CommandView } from "../pages/CommandView";
import { JointTable } from "../pages/JointTable";
import { useBuilder } from "./BuilderContext";
import { ItemPage } from "./ItemPage";
import { commandRangeSchema } from "./layout";
import type { OpenManager } from "./layout";
import type { BuildCheck } from "./useBuildCheck";

export interface ManagerPageProps {
  open: OpenManager;
  buildCheck: BuildCheck;
  /** Open an item or joint, or the manager's own settings for null */
  onSelectItem: (item: string | null) => void;
  onShowSettings: () => void;
}

/** The open manager's page, in the middle: a table of its joints or items, or its command ranges. */
export function ManagerPage({ open, buildCheck, onSelectItem, onShowSettings }: ManagerPageProps) {
  const { registry } = useBuilder();
  const commandRange = commandRangeSchema(open);
  const isJointPage = hasJointPage(open.manager, registry);

  if (isJointPage) {
    return (
      <main className="item-host">
        <JointTable open={open} onSelect={onSelectItem} />
      </main>
    );
  }
  if (commandRange) {
    return (
      <main className="item-host">
        <CommandView open={open} onShowSettings={onShowSettings} />
      </main>
    );
  }
  return <ItemPage open={open} buildCheck={buildCheck} onSelectItem={onSelectItem} />;
}
