import { useContext, useState } from "react";
import { FormContext } from "../forms/formContext";
import type { Experiment } from "../shared/api";
import { useBuilder } from "./BuilderContext";
import { BuilderMenu } from "./BuilderMenu";
import { CheckBanner } from "./CheckBanner";
import { DeleteSpec } from "./DeleteSpec";
import { DuplicateSpec } from "./DuplicateSpec";
import { ExportCode } from "./ExportCode";
import { FileNotice } from "./FileNotice";
import { HistoryIcon } from "./HistoryIcon";
import { ProblemList } from "./ProblemList";
import { RenameSpec } from "./RenameSpec";
import { SettingSearch } from "./SettingSearch";
import { StatusButton } from "./StatusButton";
import type { BuildCheck } from "./useBuildCheck";
import type { Popover } from "./usePopover";
import type { SpecFile } from "./useSpecFile";
import type { SpecHistory } from "./useSpecHistory";

interface BuilderToolbarProps {
  history: SpecHistory;
  file: SpecFile;
  buildCheck: BuildCheck;
  /** Why the catalog couldn't be read, if it couldn't */
  catalogError: string | null;
  problemList: Popover;
  exportPanel: Popover;
  onShowJson: () => void;
  /** Open another experiment, like the code a spec was exported to */
  onOpenExperiment: (experimentId: string) => void;
  /** Called after a copy of the spec is made */
  onDuplicated: (copy: Experiment) => void;
  /** Called after the spec is deleted */
  onDeleted: () => void;
}

/** The builder's buttons in the top bar, and the popovers under them. */
export function BuilderToolbar({
  history,
  file,
  buildCheck,
  catalogError,
  problemList,
  exportPanel,
  onShowJson,
  onOpenExperiment,
  onDuplicated,
  onDeleted,
}: BuilderToolbarProps) {
  const { experimentId } = useBuilder();
  const { problems } = useContext(FormContext);
  const { steps, undo, redo } = history;
  const [renaming, setRenaming] = useState(false);
  const [duplicating, setDuplicating] = useState(false);
  const [deleting, setDeleting] = useState(false);
  return (
    <div className="builder-tools">
      <button className="icon-button" onClick={undo} disabled={!steps.undo} title="Undo (⌘Z)" aria-label="Undo">
        <HistoryIcon />
      </button>
      <button className="icon-button" onClick={redo} disabled={!steps.redo} title="Redo (⌘⇧Z)" aria-label="Redo">
        <HistoryIcon redo />
      </button>
      <StatusButton file={file} problemList={problemList} />
      {catalogError && (
        <span className="bad tool-error" title={catalogError}>
          Couldn't read the catalog
        </span>
      )}
      {file.saveError && (
        <span className="bad tool-error" title={file.saveError}>
          Not saved
        </span>
      )}
      <SettingSearch />
      <BuilderMenu
        buildCheck={buildCheck}
        button={exportPanel.button}
        onRename={() => setRenaming(true)}
        onDuplicate={() => setDuplicating(true)}
        onShowJson={onShowJson}
        onExport={exportPanel.open}
        onDelete={() => setDeleting(true)}
      />
      {file.dirty && (
        <button className="button secondary" onClick={file.save} disabled={file.saving} title="⌘S">
          Save
        </button>
      )}
      {problemList.isOpen && problems.length > 0 && <ProblemList onClose={problemList.close} />}
      {buildCheck.result && <CheckBanner result={buildCheck.result} onClose={buildCheck.dismiss} />}
      <FileNotice file={file} />
      {renaming && <RenameSpec onClose={() => setRenaming(false)} />}
      {duplicating && <DuplicateSpec file={file} onCreated={onDuplicated} onClose={() => setDuplicating(false)} />}
      {deleting && <DeleteSpec onDeleted={onDeleted} onClose={() => setDeleting(false)} />}
      {exportPanel.isOpen && (
        <ExportCode
          experimentId={experimentId}
          dirty={file.dirty}
          problems={problems.length}
          onOpen={onOpenExperiment}
          onClose={exportPanel.closeToButton}
        />
      )}
    </div>
  );
}
