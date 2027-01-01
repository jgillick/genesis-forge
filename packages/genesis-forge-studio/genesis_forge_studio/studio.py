"""What the API's routes share: the workspace, its runs, and the catalogs and previews."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request

from genesis_forge.spec import Registry, Spec, SpecError, export, validate

from .alerts import Alerts
from .code import (
    CodeError,
    CodeFiles,
    error_report,
    forget_modules,
    importing_from,
    module_times,
)
from .deploy import DeployContents, Deployer, DeployError
from .files import (
    FileChangedError,
    WorkspaceInUseError,
    WorkspaceLock,
    move_to_trash,
    revision,
    write_text,
)
from .lifetime import Lifetime
from .metrics import ScalarReader
from .preview import Previewer
from .runs import ACTIVE_STATUSES, Device, Run, RunManager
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
        #: Who's using the studio, and when it quits by itself
        self.lifetime = Lifetime(self.has_active_run)
        self.alerts = Alerts(settings, self.lifetime.is_watching)
        self._workspace: Workspace | None = None
        self._runs: RunManager | None = None
        self._previewer: Previewer | None = None
        #: Keeps other copies of the studio out of the open workspace
        self._lock: WorkspaceLock | None = None
        if workspace is not None:
            self._use_workspace(workspace)
            self._lock = WorkspaceLock(workspace.state_dir)
        self.deployer = Deployer()
        self.tensorboard = TensorBoardProxy(self.tensorboard_roots)
        #: The metrics readers in use, by run id
        self.readers: dict[str, ScalarReader] = {}
        #: The catalogs read so far, by the modules they import
        self.registries: dict[tuple[str, ...], Registry] = {}
        #: The spec folder that modules are imported from now
        self._code_folder: Path | None = None
        #: When each file in that folder last changed, from module_times
        self._code_times: tuple[tuple[str, int], ...] = ()
        #: Held while importing. Python's modules are shared by every request.
        self._importing = threading.RLock()
        #: True once the studio is stopping, which ends the event streams that pages keep open
        self.closing = False
        #: Held while checking that a file hasn't changed and saving it
        self._saving = threading.Lock()
        #: The ids of the specs that are being moved to the trash
        self._deleting: set[str] = set()

    def has_active_run(self) -> bool:
        """Whether a run is training or waiting to."""
        return self._runs is not None and any(
            run.status in ACTIVE_STATUSES for run in self._runs.list_runs()
        )

    def _use_workspace(self, workspace: Workspace) -> None:
        self._workspace = workspace
        self._runs = RunManager(workspace, self.alerts)
        self._previewer = Previewer(workspace.state_dir / "previews")

    @property
    def workspace_path(self) -> str | None:
        """The folder of the workspace that's open, or None if none is."""
        return str(self._workspace.root) if self._workspace else None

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
        return HTTPException(409, "No workspace is open. Open one first.")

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
        if expected is None:
            return
        current = str(self.workspace.root)
        if expected != current:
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
        if self._workspace is None:
            return False
        is_trusted = self.settings.trusts(self._workspace.root)
        if is_trusted:
            return False
        return self._workspace.runs_code() or self._runs_name_code()

    def _runs_name_code(self) -> bool:
        """
        Whether a run's own copy of its spec names Python by its path. An export builds that copy,
        and the spec it came from may be gone, or have changed since.
        """
        return any(
            self.workspace.names_code(Path(run.log_dir) / "spec.json")
            for run in self.runs.list_runs()
            if run.experiment_kind == "spec"
        )

    def require_trust(self) -> None:
        """Refuse to go on when that would run code the person hasn't said may run."""
        needs_trust = self.needs_trust()
        if needs_trust:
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
            path: The workspace the person was asked about. The request is refused if another
                workspace has been opened since.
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
        current = self.workspace_path
        recent = self.settings.recent_workspaces()
        return {
            "workspace": current,
            "needs_trust": self.needs_trust(),
            "recent": [path for path in recent if path != current],
        }

    def experiments_info(self) -> dict:
        """The open workspace's experiments, and the examples a new spec can start from."""
        workspace = self.workspace
        return {
            "workspace": str(workspace.root),
            "experiments": [
                experiment.to_dict() for experiment in workspace.experiments()
            ],
            "examples": workspace.examples(),
        }

    async def open_workspace(self, folder: Path, create: bool = False) -> None:
        """
        Switch to another workspace, which the studio then opens to next time too.

        Args:
            folder: The workspace's folder.
            create: Make the folder if it isn't there.

        Raises:
            HTTPException: If the folder can't be used, or if the workspace open now has a run
                that's training or queued, which switching would stop.
        """
        folder = folder.expanduser().resolve()
        self._require_folder(folder, create)
        is_training = self.has_active_run()
        if is_training:
            raise HTTPException(
                409, "A run is training in this workspace. Stop it before switching."
            )
        workspace = Workspace.open(folder)
        is_reopening = self._workspace is not None and self._workspace.root == folder
        # Reopening the same workspace keeps the lock the studio already has. For another one,
        # take its lock before stopping anything here, in case it can't be opened.
        new_lock = None if is_reopening else self._take_lock(workspace)
        await self._stop_services()
        if new_lock is not None:
            if self._lock is not None:
                self._lock.release()
            self._lock = new_lock
        self._use_workspace(workspace)
        self.readers.clear()
        self._forget_code()
        self._runs.start()
        self.settings.opened(folder)

    @staticmethod
    def _require_folder(folder: Path, create: bool) -> None:
        """Refuse a folder that isn't there, after making it if ``create`` is True."""
        if create:
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                raise HTTPException(
                    400, f"Couldn't make {folder}: {error.strerror}"
                ) from None
        is_folder = folder.is_dir()
        if not is_folder:
            raise HTTPException(400, f"{folder} isn't a folder")

    @staticmethod
    def _take_lock(workspace: Workspace) -> WorkspaceLock:
        """Take a workspace's lock, or refuse the workspace if that isn't possible."""
        lock = WorkspaceLock(workspace.state_dir)
        try:
            lock.acquire()
        except WorkspaceInUseError as error:
            raise HTTPException(409, str(error)) from None
        except OSError as error:
            raise HTTPException(
                400, f"Couldn't write to {workspace.root}: {error.strerror}"
            ) from None
        return lock

    def tensorboard_roots(self) -> dict[str, Path]:
        """Every folder runs log to, by the name TensorBoard shows for it."""
        roots = {"studio runs": self.workspace.state_dir / "runs"}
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
        name = re.sub(r"[,:]", "-", name)
        # TensorBoard would take a single letter for a Windows drive
        return f"{name}-" if len(name) == 1 else name

    """
    Runs, experiments, and trying a spec out
    """

    def start_run(
        self, experiment_id: str, num_envs: int, max_iterations: int, device: Device
    ) -> Run:
        """Queue a training run of an experiment, as it's saved."""
        experiment = self.experiment(experiment_id)
        self._require_not_deleting(experiment_id)
        self.require_trust()
        try:
            return self.runs.create(experiment, num_envs, max_iterations, device)
        except ValueError as error:
            raise HTTPException(400, str(error)) from None

    def resume_run(self, run_id: str) -> Run:
        """Queue a run that didn't finish, to go on from its latest checkpoint."""
        run = self.run(run_id)
        # It trains in the experiment's folder, so the experiment has to be there still
        self.experiment(run.experiment_id)
        self._require_not_deleting(run.experiment_id)
        self.require_trust()
        try:
            return self.runs.resume(run)
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        except PermissionError as error:
            raise HTTPException(403, str(error)) from None

    def _require_not_deleting(self, experiment_id: str) -> None:
        """Refuse to train an experiment while its files are being moved to the trash."""
        if experiment_id in self._deleting:
            raise HTTPException(409, "This experiment is being deleted")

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

    async def deploy_run(
        self, run_id: str, checkpoint: str, contents: DeployContents
    ) -> dict:
        """
        Export one of a run's checkpoints for a robot. See :meth:`Deployer.export`.

        Raises:
            HTTPException: If it can't be exported, with the reason.
        """
        run = self.run(run_id)
        if run.experiment_kind != "spec":
            raise HTTPException(
                400,
                f"{run.name} is a code experiment, which the studio can't export. The "
                "deployment guide shows how to do it with a short script: "
                "https://docs.genesisforge.io/en/latest/guide/deployment.html",
            )
        checkpoints = [saved["file"] for saved in run.trained_with()["checkpoints"]]
        if checkpoint not in checkpoints:
            raise HTTPException(404, f"The run has no checkpoint '{checkpoint}'")
        folder = self.spec_folder(run.experiment_id)
        self.require_trust()
        try:
            return await self.deployer.export(run, folder, checkpoint, contents)
        except DeployError as error:
            raise HTTPException(422, str(error)) from None

    def reader(self, run: Run) -> ScalarReader:
        """
        The reader of a run's metrics. It's kept, so later requests only read what the run has
        logged since.
        """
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
            raise HTTPException(
                400,
                f"{experiment.name} is a code project, which the studio can only train",
            )
        return experiment

    def spec_folder(self, experiment_id: str) -> Path:
        """The spec's folder, where its own modules and its robot's files are."""
        return self.spec_experiment(experiment_id).path.parent.resolve()

    """
    The catalog of functions, and the modules it imports
    """

    def registry(
        self, imports: Sequence[str], experiment_id: str | None = None
    ) -> Registry:
        """
        The catalog of everything a spec with these imports can use.

        Args:
            imports: The modules to add to the built-in catalog.
            experiment_id: The spec the catalog is for. Its folder is searched for the modules
                first, as it is when the spec is trained.
        """
        modules = tuple(imports)
        if experiment_id is None or not modules:
            return self._read_registry(modules)
        folder = self.spec_folder(experiment_id)
        self.require_trust()
        with self._importing:
            self._use_code(folder)
            with importing_from(folder):
                return self._read_registry(modules)

    def _read_registry(self, imports: tuple[str, ...]) -> Registry:
        """The catalog for these imports. It's kept, since making one imports the modules."""
        with self._importing:
            if imports not in self.registries:
                self.registries[imports] = Registry(imports)
            return self.registries[imports]

    def _use_code(self, folder: Path) -> None:
        """
        Make ``folder`` the one that modules are imported from.

        Python keeps one module of each name, but two specs can each have their own
        ``my_rewards``. So the modules from the folder used before are forgotten. This folder's
        own modules are forgotten too if a file has changed since they were imported.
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

    """
    Specs and their code
    """

    def read_spec(self, experiment_id: str) -> dict:
        """A spec as saved, with its path, and the revision to give :meth:`save_spec`."""
        path = self.spec_experiment(experiment_id).path
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
        except ValueError as error:
            # It isn't JSON, or isn't UTF-8 text
            raise HTTPException(400, f"{path} couldn't be read: {error}") from None
        return {"path": str(path), "spec": data, "revision": revision(text)}

    def save_spec(self, experiment_id: str, data: Any, based_on: str) -> dict:
        """
        Save a spec, and return its problems and new revision. Data that can't be read as a spec
        isn't saved. A spec with other problems is saved, since it may be half done.

        Args:
            experiment_id: The spec's experiment.
            data: The whole spec.
            based_on: The revision that was edited. The save is refused if the file has changed
                since, because it would undo that change.
        """
        path = self.spec_experiment(experiment_id).path
        try:
            Spec.from_dict(data)
        except SpecError as error:
            problem = {"message": error.message, "where": error.where}
            raise HTTPException(400, problem) from None
        # Check it before writing it, so the file stays as it was if checking it fails
        errors = self.spec_errors(data, experiment_id)
        text = spec_json(data)
        # Without the lock, two saves at once could both find the file unchanged
        with self._saving:
            current_revision = revision(path.read_text(encoding="utf-8"))
            if current_revision != based_on:
                raise HTTPException(409, f"{path.name} was changed since you opened it")
            write_text(path, text)
        return {
            "errors": errors,
            "revision": revision(text),
        }

    def create_spec(self, name: str, start_from: str | None) -> Experiment:
        """
        Start a new spec. See :meth:`Workspace.starting_point` for what it can start from.

        Raises:
            HTTPException: If there's nothing called that to start from, or the file can't be made.
        """
        try:
            source = self.workspace.starting_point(start_from)
        except KeyError:
            raise HTTPException(
                404, f"nothing to start from called '{start_from}'"
            ) from None
        ids_with_runs = {run.experiment_id for run in self.runs.list_runs()}
        try:
            return self.workspace.create_spec(name, source, ids_with_runs)
        except (FileExistsError, PermissionError) as error:
            raise HTTPException(409, str(error)) from None

    async def delete_spec(self, experiment_id: str, with_runs: bool = False) -> dict:
        """
        Move a spec's file to the computer's trash, and return where the file was. Its robot's
        files and its Python modules stay where they are, since other specs can use them too.

        Args:
            experiment_id: The spec's experiment.
            with_runs: Move its runs' files to the trash too: the checkpoints, videos, logs and
                exports.

        Raises:
            HTTPException: If the spec has a run that's training or queued, its file is outside
                the workspace, or a file can't be moved to the trash.
        """
        experiment = self.spec_experiment(experiment_id)
        path = experiment.path
        runs = self.runs.list_runs(experiment_id)
        is_training = any(run.status in ACTIVE_STATUSES for run in runs)
        if is_training:
            raise HTTPException(
                409, f"{experiment.name} is training. Stop its run before deleting it."
            )
        # The examples of a Genesis Forge checkout are listed too, and the checkout may be shared
        is_in_workspace = path.parent.resolve().is_relative_to(self.workspace.root)
        if not is_in_workspace:
            raise HTTPException(
                409, f"{path} is outside the workspace, so the studio won't delete it."
            )
        self._deleting.add(experiment_id)
        try:
            # The runs go first. If one can't be moved, the spec is still there to try again from.
            if with_runs:
                for run in runs:
                    await self.runs.delete(run)
                    self.readers.pop(run.id, None)
            await asyncio.to_thread(self._trash_spec, path)
        except OSError as error:
            raise HTTPException(
                409, f"Couldn't move everything to the trash: {error}"
            ) from None
        finally:
            self._deleting.discard(experiment_id)
        return {"path": str(path)}

    def _trash_spec(self, path: Path) -> None:
        # A save that's running would write the file again after it's gone
        with self._saving:
            move_to_trash(path)

    def code_files(self, experiment_id: str) -> CodeFiles:
        """Your own Python modules in a spec's folder."""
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
            # Forget other specs' modules first. One with this name would make files.write
            # refuse the name as taken.
            self._use_code(files.folder)
        try:
            with self._saving:
                files.write(module, source, based_on)
        except CodeError as error:
            raise HTTPException(400, str(error)) from None
        except FileChangedError as error:
            raise HTTPException(409, str(error)) from None
        new_revision = revision(source)
        try:
            catalog = self.registry([module], experiment_id)
        except Exception as error:
            # Your code can raise anything when it's imported. The catalog raises a SpecError,
            # with your code's own error as its cause.
            return {
                "revision": new_revision,
                "error": error_report(error.__cause__ or error, files.path(module)),
                "functions": {},
            }
        functions = {
            name: info.category
            for name, info in catalog.functions.items()
            if name.startswith(f"{module}.")
        }
        return {"revision": new_revision, "error": None, "functions": functions}

    def export_folder(self, experiment_id: str) -> Path:
        """Where a spec's code goes by default: see :meth:`Workspace.code_folder`."""
        path = self.spec_experiment(experiment_id).path
        name = json.loads(path.read_text(encoding="utf-8")).get("name") or path.stem
        return self.workspace.code_folder(path, str(name))

    def export_spec(
        self, experiment_id: str, folder: str | None = None, overwrite: bool = False
    ) -> dict:
        """
        Write the saved spec out as a project of plain Python, which is then an experiment
        of its own, if it's in a folder the studio looks in.

        Args:
            experiment_id: The spec's experiment.
            folder: Where to write the project. It's relative to the workspace, unless it's
                absolute. Leave it out to use :meth:`export_folder`.
            overwrite: Replace the project already in the folder.
        """
        workspace = self.workspace
        path = self.spec_experiment(experiment_id).path
        if folder:
            target = workspace.typed_path(folder)
        else:
            target = self.export_folder(experiment_id)
        self._trust_own_code()
        try:
            spec = Spec.from_file(path)
            catalog = self.registry(spec.imports, experiment_id)
            written = export(spec, path, target, overwrite=overwrite, registry=catalog)
        except SpecError as error:
            raise HTTPException(400, str(error)) from None
        except FileExistsError:
            raise HTTPException(
                409, f"{workspace.shown_path(target)} already has a project in it"
            ) from None
        except Exception as error:
            # The spec's own modules can raise anything when they're imported
            raise HTTPException(400, f"{type(error).__name__}: {error}") from error
        exported_ids = [
            experiment.id
            for experiment in workspace.experiments()
            if experiment.kind == "code" and experiment.path.resolve() == target
        ]
        return {
            "folder": workspace.shown_path(target),
            "files": sorted(file.name for file in written),
            # The studio doesn't find a project exported to a folder it doesn't look in
            "experiment_id": exported_ids[0] if exported_ids else None,
        }

    def spec_errors(self, data: Any, experiment_id: str | None = None) -> list[dict]:
        """Everything wrong with a spec that can be found without building it."""
        try:
            spec = Spec.from_dict(data)
        except SpecError as error:
            return [{"message": error.message, "where": error.where}]
        try:
            catalog = self.registry(spec.imports, experiment_id)
        except HTTPException as error:
            # The workspace isn't trusted
            return [{"message": error.detail, "where": "imports"}]
        except Exception as error:
            # The spec's own modules can raise anything when they're imported
            message = f"{type(error).__name__}: {error}"
            return [{"message": message, "where": "imports"}]
        return [
            {"message": error.message, "where": error.where}
            for error in validate(spec, catalog)
        ]


def _studio(request: Request) -> Studio:
    return request.app.state.studio


#: Gives a route the app's Studio. Routers are made before the app exists, so each app keeps
#: its Studio in ``app.state``.
StudioDep = Annotated[Studio, Depends(_studio)]
