"""What the API's routes share: the workspace, its runs, and the catalogs and previews."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request

from genesis_forge.spec import Registry, Spec, SpecError, export, validate

from .code import (
    CodeError,
    CodeFiles,
    error_report,
    forget_modules,
    importing_from,
    module_times,
)
from .files import (
    FileChangedError,
    WorkspaceInUseError,
    WorkspaceLock,
    revision,
    write_text,
)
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
        #: The spec folder the modules imported now came from, and when its files last changed
        self._code_folder: Path | None = None
        self._code_times: tuple = ()
        #: Held while importing. Python's modules are shared by every request.
        self._importing = threading.RLock()
        self._lock = WorkspaceLock(workspace.state_dir) if workspace else None
        #: True once the studio is stopping, which ends the event streams that pages keep open
        self.closing = False
        #: Held while checking that a file hasn't changed and saving it
        self._saving = threading.Lock()

    # Until a workspace is open, these properties raise an error that says to pick one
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
        """
        Take the workspace, and start working through the queued runs. Needs the event loop the
        app runs in.

        Raises:
            WorkspaceInUseError: If another copy of the studio has the workspace open.
        """
        if self._lock is not None:
            self._lock.acquire()
        if self._runs is not None:
            self._runs.start()

    async def shutdown(self) -> None:
        await self._stop_services()
        if self._lock is not None:
            self._lock.release()

    async def _stop_services(self) -> None:
        """Stop the run that's training, the preview worker and TensorBoard."""
        if self._runs is not None:
            await self._runs.shutdown()
        if self._previewer is not None:
            await self._previewer.shutdown()
        await self.tensorboard.shutdown()

    def check_workspace(self, expected: str | None) -> None:
        """
        Refuse a request from a page that still shows another workspace.

        An experiment's id is its path in the workspace, so two workspaces can both have a
        ``specs/walk.json``. Without this, a page left open after a switch would save its spec
        over the other workspace's.

        Args:
            expected: The workspace the page shows, or None if the request doesn't say.
        """
        if expected is not None and expected != str(self.workspace.root):
            raise HTTPException(
                409, "The studio has switched to another workspace. Reload the page."
            )

    """
    Trust

    A spec can import the Python files beside it, so opening one from someone else could run
    their code. The studio runs none of a workspace's code until the person says it may.
    """

    def needs_trust(self) -> bool:
        """Whether the open workspace has code that the person hasn't said may run."""
        if self._workspace is None or self.settings.trusts(self._workspace.root):
            return False
        return self._workspace.runs_code()

    def require_trust(self) -> None:
        """Refuse to go on when that would run code the person hasn't said may run."""
        if self.needs_trust():
            raise HTTPException(
                403,
                f"{self.workspace.root} has Python code that the studio won't run until "
                "you trust this workspace. Look at where it came from, then click Trust "
                "in the studio.",
            )

    def trust_workspace(self, path: str) -> None:
        """
        Let the studio run the open workspace's code, from now on.

        Args:
            path: The workspace the person was asked about. It's refused if another one has been
                opened since.
        """
        self.check_workspace(path)
        self.settings.trust(self.workspace.root)
        # The catalogs were read without the workspace's own code
        self._forget_code()

    def _trust_own_code(self) -> None:
        """
        Trust the workspace before the studio writes its first code there. All of its code is
        then the person's own.
        """
        self.require_trust()
        self.settings.trust(self.workspace.root)

    """
    Workspaces
    """

    def workspace_info(self) -> dict:
        """
        The workspace that's open, if one is, whether it needs the person's trust to run its
        code, and the others opened before.
        """
        current = str(self._workspace.root) if self._workspace else None
        return {
            "workspace": current,
            "needs_trust": self.needs_trust(),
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
        workspace = Workspace.open(folder)
        reopening = self._workspace is not None and self._workspace.root == folder
        lock = self._lock if reopening else WorkspaceLock(workspace.state_dir)
        if not reopening:
            try:
                lock.acquire()
            except WorkspaceInUseError as e:
                raise HTTPException(409, str(e)) from None
            except OSError as e:
                raise HTTPException(
                    400, f"Couldn't write to {folder}: {e.strerror}"
                ) from None
        await self._stop_services()
        if self._lock is not None and not reopening:
            self._lock.release()
        self._lock = lock
        self._workspace = workspace
        self._runs = RunManager(workspace)
        self._previewer = Previewer(workspace.state_dir / "previews")
        self.readers.clear()
        self._forget_code()
        self._runs.start()
        self.settings.opened(folder)

    def tensorboard_roots(self) -> dict[str, Path]:
        """Every folder runs log to, by the name TensorBoard shows for it."""
        roots = {"spec runs": self.workspace.state_dir / "runs"}
        for experiment in self.workspace.experiments():
            if experiment.kind != "code":
                continue
            name = self._tensorboard_name(experiment.name)
            # Two folders can have the same name, so the second is shown by its path
            if name in roots:
                name = self._tensorboard_name(experiment.id.removeprefix("code:"))
            roots[name] = experiment.path / "logs"
        return roots

    @staticmethod
    def _tensorboard_name(name: str) -> str:
        """A name without the commas and colons that separate folders in ``--logdir_spec``."""
        return re.sub(r"[,:]", "-", name)

    def start_run(
        self, experiment_id: str, num_envs: int, max_iterations: int, device: str
    ) -> Run:
        """Queue a training run of an experiment, as it's saved."""
        experiment = self.experiment(experiment_id)
        self.require_trust()
        try:
            return self.runs.create(experiment, num_envs, max_iterations, device)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    async def check_build(self, experiment_id: str) -> dict:
        """Build a saved spec's environment. See :meth:`Previewer.check`."""
        path = self.spec_experiment(experiment_id).path
        self.require_trust()
        return await self.previewer.check(path)

    async def try_function(
        self, experiment_id: str, spec: dict, fn: dict, joints: dict[str, float]
    ) -> dict:
        """Run one function on a spec's robot. See :meth:`Previewer.try_function`."""
        folder = self.spec_folder(experiment_id)
        self.require_trust()
        return await self.previewer.try_function(spec, folder, fn, joints)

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
        return self.spec_experiment(experiment_id).path.parent.resolve()

    def registry(
        self, imports: Sequence[str], experiment: str | None = None
    ) -> Registry:
        """
        The catalog for these imports. Reading it imports them, so it's kept.

        A spec's own modules sit next to it, where its training finds them (it runs in that
        folder), so the catalog looks there first.
        """
        key = tuple(imports)
        if experiment is None or not key:
            return self._read_registry(key)
        folder = self.spec_folder(experiment)
        self.require_trust()
        with self._importing:
            self._use_code(folder)
            with importing_from(folder):
                return self._read_registry(key)

    def _read_registry(self, imports: tuple[str, ...]) -> Registry:
        with self._importing:
            if imports not in self.registries:
                self.registries[imports] = Registry(imports)
            return self.registries[imports]

    def _use_code(self, folder: Path) -> None:
        """
        Make ``folder`` the one that modules are imported from.

        Python keeps one module of each name, and two specs can each have a ``my_rewards``
        beside them. The modules of the folder used before are forgotten, and so are this
        folder's own if a file has changed since they were imported.
        """
        times = module_times(folder)
        if folder == self._code_folder and times == self._code_times:
            return
        self._forget_code()
        forget_modules(folder)
        self._code_folder = folder
        self._code_times = times

    def _forget_code(self) -> None:
        """Forget the modules imported from a spec's folder, and the catalogs that list them."""
        with self._importing:
            if self._code_folder is not None:
                forget_modules(self._code_folder)
            self._code_folder = None
            self.registries.clear()

    def read_spec(self, experiment_id: str) -> dict:
        """A spec as saved, with its path, and the revision to give :meth:`save_spec`."""
        path = self.spec_experiment(experiment_id).path
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
        except ValueError as e:  # not JSON, or not UTF-8 text
            raise HTTPException(400, f"{path} couldn't be read: {e}") from None
        return {"path": str(path), "spec": data, "revision": revision(text)}

    def save_spec(self, experiment_id: str, data: Any, based_on: str) -> dict:
        """
        Save a spec, and return its problems and new revision. One that can't be read isn't
        saved. One with other problems is, since it may be half done.

        Args:
            experiment_id: The spec's experiment.
            data: The whole spec.
            based_on: The revision that was edited. The save is refused if the file has changed
                since, because it would undo that change.
        """
        path = self.spec_experiment(experiment_id).path
        try:
            Spec.from_dict(data)
        except SpecError as e:
            raise HTTPException(400, {"message": e.message, "where": e.where}) from None
        text = spec_json(data)
        # Two saves at once would otherwise both find the file unchanged
        with self._saving:
            if revision(path.read_text(encoding="utf-8")) != based_on:
                raise HTTPException(409, f"{path.name} was changed since you opened it")
            write_text(path, text)
        return {
            "errors": self.spec_errors(data, experiment_id),
            "revision": revision(text),
        }

    def code_files(self, experiment_id: str) -> CodeFiles:
        """The modules of your own next to a spec."""
        return CodeFiles(self.spec_folder(experiment_id))

    def read_code(self, experiment_id: str, module: str) -> dict:
        """
        A module's code, and the revision to give :meth:`save_code`. Both are None when there's
        no such module yet.
        """
        source = self.code_files(experiment_id).read(module)
        return {
            "module": module,
            "source": source,
            "revision": None if source is None else revision(source),
        }

    def save_code(
        self, experiment_id: str, module: str, source: str, based_on: str | None
    ) -> dict:
        """
        Save a module and import it again. Returns its new revision, the error it raises, if it
        does, and the functions in it, by category.

        Args:
            experiment_id: The spec the module is next to.
            module: The module's name.
            source: Its new code.
            based_on: The revision that was edited, or None for a new module. The save is
                refused if the file has changed since, because it would undo that change.
        """
        files = self.code_files(experiment_id)
        self._trust_own_code()
        with self._importing:
            # Another spec's module of the same name would look like one that's taken
            self._use_code(files.folder)
        try:
            with self._saving:
                files.write(module, source, based_on)
        except CodeError as e:
            raise HTTPException(400, str(e)) from None
        except FileChangedError as e:
            raise HTTPException(409, str(e)) from None
        saved = {"revision": revision(source)}
        try:
            catalog = self.registry([module], experiment_id)
        except Exception as e:  # your code can fail any way at all
            # A failed import is reported as a SpecError; what failed is the cause
            return {
                **saved,
                "error": error_report(e.__cause__ or e, files.path(module)),
                "functions": {},
            }
        return {
            **saved,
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
        self._trust_own_code()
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
        except Exception as e:  # the spec's own modules can fail any way at all
            raise HTTPException(400, f"{type(e).__name__}: {e}") from e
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
        except HTTPException as e:  # the workspace isn't trusted
            return [{"message": e.detail, "where": "imports"}]
        except Exception as e:  # an import that fails can fail any way at all
            return [{"message": f"{type(e).__name__}: {e}", "where": "imports"}]
        return [
            {"message": e.message, "where": e.where} for e in validate(spec, catalog)
        ]


def _studio(request: Request) -> Studio:
    return request.app.state.studio


#: Gives a route the app's Studio. Routers are made before the app exists, so each app keeps
#: its Studio in ``app.state``.
StudioDep = Annotated[Studio, Depends(_studio)]
