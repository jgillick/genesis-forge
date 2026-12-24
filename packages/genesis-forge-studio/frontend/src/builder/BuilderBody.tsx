import type { NameTarget } from "../forms/formContext";
import { useBuilder } from "./BuilderContext";
import { InspectorPane } from "./InspectorPane";
import { commandRangeSchema, layoutOf, openManagerOf } from "./layout";
import { ManagerPage } from "./ManagerPage";
import { Outline } from "./Outline";
import { PhoneBack } from "./PhoneBack";
import type { BuildCheck } from "./useBuildCheck";
import type { BuilderPanels } from "./useBuilderPanels";
import type { RobotPreviewState } from "./useRobotPreview";
import type { SceneActions } from "./useSceneActions";
import { ViewerPane } from "./ViewerPane";

interface BuilderBodyProps {
  panels: BuilderPanels;
  actions: SceneActions;
  robot: RobotPreviewState;
  buildCheck: BuildCheck;
  /** The joints or links to show on the robot in place of the selection's */
  pointed: NameTarget | null;
}

/** The builder under the top bar: the outline, the open manager's page, the 3D view and the inspector. */
export function BuilderBody({ panels, actions, robot, buildCheck, pointed }: BuilderBodyProps) {
  const { spec, registry, selection } = useBuilder();
  const { pinned, inspectorOpen, settingsAsked, showOutline } = panels;
  const open = openManagerOf(spec, registry, selection);
  const layout = layoutOf({ open, registry, selection, pinned, inspectorOpen });

  // The manager whose page is in the middle
  const pageManager = layout === "items" ? open : null;
  // The page is open but no settings were asked for, so a narrow screen keeps the inspector hidden
  const unasked = pageManager !== null && !pageManager.item && !settingsAsked;
  const pageEditsRange = pageManager !== null && commandRangeSchema(pageManager) !== undefined;

  const classes = [
    "builder-body",
    layout,
    !inspectorOpen && "no-inspector",
    unasked && "unasked",
    showOutline && "phone-outline",
  ];
  return (
    <div className={classes.filter(Boolean).join(" ")}>
      {!showOutline && (
        <PhoneBack
          managerOverTable={unasked ? null : pageManager}
          onBackToTable={panels.backToTable}
          onShowOutline={() => panels.setShowOutline(true)}
        />
      )}
      <Outline onAddManager={actions.addManager} onAddObjects={actions.addObjects} />
      {pageManager && (
        <ManagerPage
          open={pageManager}
          buildCheck={buildCheck}
          onSelectItem={panels.selectItem}
          onShowSettings={panels.showSettings}
        />
      )}
      <ViewerPane
        robot={robot}
        open={open}
        pointed={pointed}
        isLarge={layout === "scene"}
        pinned={pinned}
        onPin={panels.setPinned}
        onMoveSensor={actions.moveSensor}
      />
      {inspectorOpen && (
        <InspectorPane
          isWide={layout === "editor"}
          drawn={pageEditsRange ? "range" : undefined}
          onClose={panels.closeInspector}
        />
      )}
    </div>
  );
}
