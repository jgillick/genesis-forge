"""What the API's routes share: the workspace, its runs, and the catalogs and previews."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request

from genesis_forge.spec import Registry, Spec, SpecError, export, upgrade, validate

from .code import CodeError, CodeFiles, error_report, forget_modules
from .metrics import ScalarReader
from .preview import Previewer
from .runs import ACTIVE_STATUSES, Run, RunManager
from .settings import Settings
from .tensorboard import TensorBoardProxy
from .workspace import Experiment, Workspace, spec_json


class Studio:
    """
    The studio's state, one for each app, which every route reaches through ``StudioDep``.

    Args:
        workspace: Where its experiments are, or ``None`` until one is picked in the browser.
        settings: Where the workspaces opened are remembered.
    """

    def __init__(self, workspace: Workspace | None, settings: Settings):
        self.settings = settings
        self._workspace = workspace
        self._runs = RunManager(workspace) if workspace else None
        self._previewer = (
            Previewer(workspace.state_dir / "previews") if workspace else None
        )
        self.tensorboard = TensorBoardProxy(self.tensorboard_roots)
        self.readers: dict[str, ScalarReader] = {}
        self.registries: dict[tuple[str, ...], Registry] = {}

    # These need a workspace, which the studio may not have yet. A request for one before
    # then is told to pick one.
    @property
    def workspace(self) -> Workspace:
        if self._workspace is None:
            raise self._no_workspace()
        return self._workspace

    @property
    def runs(self) -> RunManager:
        if self._runs is None:
            raise self._no_workspace()
        return self._runs

    @property
    def previewer(self) -> Previewer:
        if self._previewer is None:
            raise self._no_workspace()
        return self._previewer

    @staticmethod
    def _no_workspace() -> HTTPException:
        return HTTPException(409, "No workspace is open. Pick one in the studio first.")

    def start(self) -> None:
        """Start working through the queued runs. Needs the event loop the app runs in."""
        if self._runs is not None:
            self._runs.start()

    async def shutdown(self) -> None:
        if self._runs is not None:
            await self._runs.shutdown()
        if self._previewer is not None:
            await self._previewer.shutdown()
        await self.tensorboard.shutdown()

    def workspace_info(self) -> dict:
        """The workspace that's open, if one is, and the others opened before."""
        current = str(self._workspace.root) if self._workspace else None
        return {
            "workspace": current,
            "recent": [p for p in self.settings.recent_workspaces() if p != current],
        }

    async def open_workspace(self, folder: Path, create: bool = False) -> None:
        """
        Switch to another workspace, which the studio then opens to next time too.

        Args:
            folder: The workspace's folder.
            create: Make the folder if it isn't there.

        Raises:
            HTTPException: If the folder isn't there, or a run is training in this workspace,
                which switching would stop.
        """
        folder = folder.expanduser().resolve()
        if create:
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise HTTPException(
                    400, f"Couldn't make {folder}: {e.strerror}"
                ) from None
        if not folder.is_dir():
            raise HTTPException(400, f"{folder} isn't a folder")
        if self._runs is not None and any(
            run.status in ACTIVE_STATUSES for run in self._runs.list_runs()
        ):
            raise HTTPException(
                409, "A run is training in this workspace. Stop it before switching."
            )
        await self.shutdown()
        workspace = Workspace.open(folder)
        self._workspace = workspace
        self._runs = RunManager(workspace)
        self._previewer = Previewer(workspace.state_dir / "previews")
        self.readers.clear()
        self.registries.clear()
        self._runs.start()
        self.settings.opened(folder)

    def tensorboard_roots(self) -> dict[str, Path]:
        """Every folder runs log to, by the name TensorBoard shows for it."""
        roots = {"spec runs": self.workspace.state_dir / "runs"}
        for experiment in self.workspace.experiments():
            if experiment.kind == "code":
                roots[experiment.name] = experiment.path / "logs"
        return roots

    def run(self, run_id: str) -> Run:
        try:
            return self.runs.get(run_id)
        except KeyError:
            raise HTTPException(404, f"no run '{run_id}'") from None

    def reader(self, run: Run) -> ScalarReader:
        """A run's metrics, kept so its event files are only read again when they change."""
        if run.id not in self.readers:
            self.readers[run.id] = ScalarReader(Path(run.log_dir))
        return self.readers[run.id]

    def experiment(self, experiment_id: str) -> Experiment:
        try:
            return self.workspace.experiment(experiment_id)
        except KeyError:
            raise HTTPException(404, f"no experiment '{experiment_id}'") from None

    def spec_experiment(self, experiment_id: str) -> Experiment:
        experiment = self.experiment(experiment_id)
        if experiment.kind != "spec":
            raise HTTPException(400, f"{experiment.name} isn't a spec")
        return experiment

    def spec_folder(self, experiment_id: str) -> Path:
        """The spec's folder, where its own modules and its robot's files are."""
        return self.spec_experiment(experiment_id).path.parent

    def registry(
        self, imports: Sequence[str], experiment: str | None = None
    ) -> Registry:
        """
        The catalog for these imports. Reading it imports them, so it's kept.

        A spec's own modules sit next to it, where its training finds them (it runs in that
        folder), so the catalog looks there too.
        """
        if experiment is not None:
            folder = str(self.spec_folder(experiment))
            if folder not in sys.path:
                sys.path.append(folder)
        key = tuple(imports)
        if key not in self.registries:
            self.registries[key] = Registry(key)
        return self.registries[key]

    def forget_code(self, folder: Path) -> None:
        """
        Forget the modules in ``folder``, which have been edited, so they're imported again.
        Every catalog that imported one is out of date too; they're quick to read again.
        """
        forget_modules(folder)
        self.registries.clear()

    def read_spec(self, experiment_id: str) -> dict:
        """
        A spec experiment's JSON, brought up to date if an older studio saved it. It's saved
        in the new form the next time it's edited.
        """
        return upgrade(json.loads(self.spec_experiment(experiment_id).path.read_text()))

    def save_spec(self, experiment_id: str, data: Any) -> list[dict]:
        """
        Save a spec, and return its problems. One that can't be read isn't saved; one with
        other problems is, since it may be half done.
        """
        path = self.spec_experiment(experiment_id).path
        try:
            Spec.from_dict(data)
        except SpecError as e:
            raise HTTPException(400, {"message": e.message, "where": e.where}) from None
        tmp = path.with_suffix(".tmp")
        tmp.write_text(spec_json(data))
        tmp.replace(path)
        return self.spec_errors(data, experiment_id)

    def code_files(self, experiment_id: str) -> CodeFiles:
        """The modules of your own next to a spec."""
        return CodeFiles(self.spec_folder(experiment_id))

    def save_code(self, experiment_id: str, module: str, source: str) -> dict:
        """
        Save a module and import it again. Returns the error it raises, if it does, and the
        functions in it, by category.
        """
        files = self.code_files(experiment_id)
        try:
            files.write(module, source)
        except CodeError as e:
            raise HTTPException(400, str(e)) from None
        self.forget_code(files.folder)
        try:
            catalog = self.registry([module], experiment_id)
        except Exception as e:  # your code can fail any way at all
            # A failed import is reported as a SpecError; what failed is the cause
            return {
                "error": error_report(e.__cause__ or e, files.path(module)),
                "functions": {},
            }
        return {
            "error": None,
            "functions": {
                name: info.category
                for name, info in catalog.functions.items()
                if name.startswith(f"{module}.")
            },
        }

    def export_folder(self, experiment_id: str) -> Path:
        """Where a spec's code goes by default: see :meth:`Workspace.code_folder`."""
        path = self.spec_experiment(experiment_id).path
        name = json.loads(path.read_text()).get("name") or path.stem
        return self.workspace.code_folder(path, str(name))

    def export_spec(
        self, experiment_id: str, folder: str | None = None, overwrite: bool = False
    ) -> dict:
        """
        Write the saved spec out as a project of plain Python, which is then an experiment
        of its own, if it's in a folder the studio looks in.

        Args:
            folder: Relative to the workspace, unless it's absolute. Leave it out for
                :meth:`export_folder`.
            overwrite: Replace the project already in the folder.
        """
        workspace = self.workspace
        path = self.spec_experiment(experiment_id).path
        target = (
            workspace.typed_path(folder)
            if folder
            else self.export_folder(experiment_id)
        )
        try:
            spec = Spec.from_file(path)
            catalog = self.registry(spec.imports, experiment_id)
            written = export(spec, path, target, overwrite=overwrite, registry=catalog)
        except SpecError as e:
            raise HTTPException(400, str(e)) from None
        except FileExistsError:
            raise HTTPException(
                409, f"{workspace.shown_path(target)} already has a project in it"
            ) from None
        found = next(
            (
                e.id
                for e in workspace.experiments()
                if e.kind == "code" and e.path.resolve() == target
            ),
            None,
        )
        return {
            "folder": workspace.shown_path(target),
            "files": sorted(p.name for p in written),
            "experiment_id": found,
        }

    def spec_errors(self, data: Any, experiment: str | None = None) -> list[dict]:
        """Everything wrong with a spec that can be found without building it."""
        try:
            spec = Spec.from_dict(data)
        except SpecError as e:
            return [{"message": e.message, "where": e.where}]
        try:
            catalog = self.registry(spec.imports, experiment)
        except Exception as e:  # an import that fails can fail any way at all
            return [{"message": f"{type(e).__name__}: {e}", "where": "imports"}]
        return [
            {"message": e.message, "where": e.where} for e in validate(spec, catalog)
        ]


def _studio(request: Request) -> Studio:
    return request.app.state.studio


#: A route's parameter for the app's Studio. The routers are made at import, before any
#: app, so they can't hold one; each app keeps its own in ``app.state``.
StudioDep = Annotated[Studio, Depends(_studio)]
