"""What the API's routes share: the workspace, its runs, and the catalogs and previews."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request

from genesis_forge.spec import Registry, Spec, SpecError, validate

from .code import forget_modules
from .metrics import ScalarReader
from .preview import Previewer
from .runs import Run, RunManager
from .tensorboard import TensorBoardProxy
from .workspace import Experiment, Workspace


class Studio:
    """
    The studio's state, one for each app, which every route reaches through ``StudioDep``.

    Args:
        workspace: Where its experiments are.
    """

    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        self.runs = RunManager(workspace)
        self.previewer = Previewer(workspace.state_dir / "previews")
        self.tensorboard = TensorBoardProxy(self.tensorboard_roots)
        self.readers: dict[str, ScalarReader] = {}
        self.registries: dict[tuple[str, ...], Registry] = {}

    async def shutdown(self) -> None:
        await self.runs.shutdown()
        await self.tensorboard.shutdown()
        await self.previewer.shutdown()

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
