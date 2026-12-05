"""The studio's web server: the API, the TensorBoard proxy, and the built frontend."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from genesis_forge.spec import Registry, Spec, SpecError, validate

from .code import CodeError, CodeFiles, error_report, forget_modules
from .metrics import TRAINING_TAGS, ScalarReader, group_tags, list_videos
from .preview import Previewer, PreviewError
from .robots import RobotFiles, built_in_robots
from .runs import Run, RunManager
from .tensorboard import PATH_PREFIX, TensorBoardProxy
from .workspace import Experiment, Workspace, spec_json

STATIC_DIR = Path(__file__).parent / "static"

# How often the event stream checks a run for changes
EVENT_INTERVAL_SEC = 1.0
# A comment is sent this often, so idle connections aren't closed along the way
KEEPALIVE_SEC = 15.0


class RunRequest(BaseModel):
    experiment_id: str
    num_envs: int = Field(gt=0)
    max_iterations: int = Field(gt=0)
    device: Literal["gpu", "cpu"] = "gpu"


class NewSpecRequest(BaseModel):
    name: str = Field(min_length=1)
    #: The id of a spec experiment to copy, or none for a robot on a plane
    copy_from: str | None = None


class RobotPreviewRequest(BaseModel):
    experiment_id: str
    #: The spec's ``scene.robot``, as edited, which may not be saved yet
    robot: dict[str, Any]


class PoseRequest(RobotPreviewRequest):
    #: Positions by joint name, in radians or metres
    joints: dict[str, float]


class RaysRequest(BaseModel):
    pattern: dict[str, Any]


class CodeRequest(BaseModel):
    source: str


class TryRequest(BaseModel):
    experiment_id: str
    #: The spec as edited, which may not be saved yet
    spec: dict[str, Any]
    #: The function to try, as ``{"$fn": ..., "args": ...}``
    fn: dict[str, Any]
    #: The robot's pose, as the builder has it: positions by joint name
    joints: dict[str, float]


def create_app(workspace: Workspace) -> FastAPI:
    runs: RunManager | None = None
    readers: dict[str, ScalarReader] = {}
    registries: dict[tuple[str, ...], Registry] = {}
    previewer = Previewer(workspace.state_dir / "previews")

    def tensorboard_roots() -> dict[str, Path]:
        roots = {"spec runs": workspace.state_dir / "runs"}
        for experiment in workspace.experiments():
            if experiment.kind == "code":
                roots[experiment.name] = experiment.path / "logs"
        return roots

    tensorboard = TensorBoardProxy(tensorboard_roots())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal runs
        runs = RunManager(workspace)
        runs.start()
        yield
        await runs.shutdown()
        await tensorboard.shutdown()
        await previewer.shutdown()

    app = FastAPI(title="Genesis Forge Studio", lifespan=lifespan)

    def get_run(run_id: str) -> Run:
        assert runs is not None
        try:
            return runs.get(run_id)
        except KeyError:
            raise HTTPException(404, f"no run '{run_id}'") from None

    def reader(run: Run) -> ScalarReader:
        if run.id not in readers:
            readers[run.id] = ScalarReader(Path(run.log_dir))
        return readers[run.id]

    def spec_experiment(experiment_id: str) -> Experiment:
        try:
            experiment = workspace.experiment(experiment_id)
        except KeyError:
            raise HTTPException(404, f"no experiment '{experiment_id}'") from None
        if experiment.kind != "spec":
            raise HTTPException(400, f"{experiment.name} isn't a spec")
        return experiment

    def registry(imports: Sequence[str], experiment: str | None = None) -> Registry:
        """
        The catalog for these imports. Reading it imports them, so it's kept.

        A spec's own modules sit next to it, where its training finds them (it runs in that
        folder), so the catalog looks there too.
        """
        if experiment is not None:
            folder = str(spec_experiment(experiment).path.parent)
            if folder not in sys.path:
                sys.path.append(folder)
        key = tuple(imports)
        if key not in registries:
            registries[key] = Registry(key)
        return registries[key]

    def spec_errors(data: Any, experiment: str | None = None) -> list[dict]:
        """Everything wrong with a spec that can be found without building it."""
        try:
            spec = Spec.from_dict(data)
        except SpecError as e:
            return [{"message": e.message, "where": e.where}]
        try:
            catalog = registry(spec.imports, experiment)
        except Exception as e:  # an import that fails can fail any way at all
            return [{"message": f"{type(e).__name__}: {e}", "where": "imports"}]
        return [
            {"message": e.message, "where": e.where} for e in validate(spec, catalog)
        ]

    """
    Experiments and runs
    """

    @app.get("/api/experiments")
    def experiments():
        return {
            "workspace": str(workspace.root),
            "experiments": [e.to_dict() for e in workspace.experiments()],
        }

    @app.get("/api/runs")
    def list_runs(experiment: str | None = None):
        assert runs is not None
        return [run.to_dict() for run in runs.list_runs(experiment)]

    # Async, like the log endpoint below: the run manager's queue and buffers belong to the event loop
    @app.post("/api/runs")
    async def create_run(body: RunRequest):
        assert runs is not None
        try:
            experiment = workspace.experiment(body.experiment_id)
        except KeyError:
            raise HTTPException(404, f"no experiment '{body.experiment_id}'") from None
        try:
            run = runs.create(
                experiment, body.num_envs, body.max_iterations, body.device
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return run.to_dict()

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str):
        return get_run(run_id).to_dict()

    @app.post("/api/runs/{run_id}/stop")
    async def stop_run(run_id: str):
        assert runs is not None
        run = get_run(run_id)
        await runs.stop(run.id)
        return run.to_dict()

    @app.get("/api/runs/{run_id}/log")
    async def run_log(
        run_id: str, after: int = 0, limit: Annotated[int, Query(le=5000)] = 500
    ):
        assert runs is not None
        lines, count = runs.log(get_run(run_id).id).since(after, limit)
        return {"lines": lines, "count": count}

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request, log_after: int = 0):
        """
        A server-sent event stream of the run's changes: ``run`` when its status or progress
        changes, ``log`` with new output lines, and ``video`` when a new video is saved.
        """
        assert runs is not None
        run = get_run(run_id)
        log = runs.log(run.id)

        async def stream():
            last_run = None
            last_video = None
            after = log_after
            idle = 0.0
            while not await request.is_disconnected():
                events = []
                state = run.to_dict()
                if state != last_run:
                    events.append(("run", state))
                    last_run = state
                lines, after_now = log.since(after)
                if lines:
                    events.append(("log", {"lines": lines, "count": after_now}))
                after = after_now
                videos = await asyncio.to_thread(list_videos, Path(run.log_dir))
                if videos and videos[0]["name"] != last_video:
                    last_video = videos[0]["name"]
                    events.append(("video", videos[0]))
                if events:
                    idle = 0.0
                    for name, data in events:
                        yield f"event: {name}\ndata: {json.dumps(data)}\n\n"
                else:
                    idle += EVENT_INTERVAL_SEC
                    if idle >= KEEPALIVE_SEC:
                        idle = 0.0
                        yield ": keepalive\n\n"
                await asyncio.sleep(EVENT_INTERVAL_SEC)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    """
    Specs
    """

    @app.get("/api/registry")
    def get_registry(
        imports: Annotated[list[str] | None, Query()] = None,
        experiment: str | None = None,
    ):
        try:
            return registry(imports or [], experiment).to_dict()
        except HTTPException:
            raise
        except Exception as e:  # an import that fails can fail any way at all
            raise HTTPException(400, f"{type(e).__name__}: {e}") from e

    @app.get("/api/spec")
    def get_spec(experiment: str):
        path = spec_experiment(experiment).path
        return {"path": str(path), "spec": json.loads(path.read_text())}

    @app.put("/api/spec")
    def save_spec(experiment: str, spec: Annotated[dict[str, Any], Body()]):
        """
        Save a spec. One that can't be read isn't saved; one with other problems is, since
        it may be half done, and its problems are returned.
        """
        path = spec_experiment(experiment).path
        try:
            Spec.from_dict(spec)
        except SpecError as e:
            raise HTTPException(400, {"message": e.message, "where": e.where}) from None
        tmp = path.with_suffix(".tmp")
        tmp.write_text(spec_json(spec))
        tmp.replace(path)
        return {"errors": spec_errors(spec, experiment)}

    @app.post("/api/spec/validate")
    def validate_spec(
        spec: Annotated[dict[str, Any], Body()], experiment: str | None = None
    ):
        return {"errors": spec_errors(spec, experiment)}

    @app.post("/api/spec/check")
    async def check_spec(experiment: str):
        """Build the saved spec's environment, to find what only building it shows."""
        return await previewer.check(spec_experiment(experiment).path)

    @app.post("/api/specs")
    def new_spec(body: NewSpecRequest):
        source = spec_experiment(body.copy_from).path if body.copy_from else None
        try:
            return workspace.create_spec(body.name, source).to_dict()
        except FileExistsError as e:
            raise HTTPException(409, str(e)) from None

    """
    Previews
    """

    @app.post("/api/preview/robot")
    async def preview_robot(body: RobotPreviewRequest):
        path = spec_experiment(body.experiment_id).path
        try:
            key, meta = await previewer.robot(body.robot, path.parent)
        except PreviewError as e:
            raise HTTPException(422, str(e)) from None
        return {"key": key, **meta}

    @app.get("/api/preview/robot/{key}.glb")
    def preview_robot_glb(key: str):
        path = previewer.robot_glb(key)
        if path is None:
            raise HTTPException(404, f"no robot preview '{key}'")
        return FileResponse(path, media_type="model/gltf-binary")

    @app.get("/api/robots")
    def robots(experiment: str):
        """Robots to pick for a spec: Genesis's own, and the ones in the workspace."""
        files = RobotFiles(workspace, spec_experiment(experiment).path.parent)
        return {"built_in": built_in_robots(), "workspace": files.in_workspace()}

    @app.get("/api/files")
    def browse(experiment: str, path: str | None = None):
        """A folder on this computer, to pick a robot file from. The spec's own by default."""
        files = RobotFiles(workspace, spec_experiment(experiment).path.parent)
        try:
            return files.folder(Path(path) if path else None)
        except OSError as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/api/preview/pose")
    async def preview_pose(body: PoseRequest):
        path = spec_experiment(body.experiment_id).path
        try:
            return await previewer.pose(body.robot, path.parent, body.joints)
        except PreviewError as e:
            raise HTTPException(422, str(e)) from None

    """
    Your own functions, in modules next to the spec
    """

    def code_files(experiment: str) -> CodeFiles:
        return CodeFiles(spec_experiment(experiment).path.parent)

    @app.get("/api/code")
    def list_code(experiment: str):
        return {"modules": code_files(experiment).modules()}

    @app.get("/api/code/{module}")
    def get_code(experiment: str, module: str):
        files = code_files(experiment)
        try:
            return {"module": module, "source": files.read(module)}
        except CodeError as e:
            raise HTTPException(400, str(e)) from None

    @app.put("/api/code/{module}")
    def save_code(experiment: str, module: str, body: CodeRequest):
        """
        Save a module and import it again, reporting the error it raises, if it does, and the
        functions in it.
        """
        files = code_files(experiment)
        try:
            files.write(module, body.source)
        except CodeError as e:
            raise HTTPException(400, str(e)) from None
        # Every catalog that imported it is out of date; they're quick to read again
        forget_modules(files.folder)
        registries.clear()
        try:
            catalog = registry([module], experiment)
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

    @app.post("/api/code/try")
    async def try_function(body: TryRequest):
        """Run a function on the robot as it's posed, in the preview worker."""
        path = spec_experiment(body.experiment_id).path
        try:
            return await previewer.try_function(
                body.spec, path.parent, body.fn, body.joints
            )
        except PreviewError as e:
            raise HTTPException(422, str(e)) from None

    @app.post("/api/preview/rays")
    async def preview_rays(body: RaysRequest):
        try:
            return await previewer.rays(body.pattern)
        except PreviewError as e:
            raise HTTPException(422, str(e)) from None

    """
    Metrics and videos
    """

    @app.get("/api/runs/{run_id}/tags")
    def run_tags(run_id: str):
        tags = reader(get_run(run_id)).tags()
        return {"training": list(TRAINING_TAGS), "groups": group_tags(tags)}

    @app.get("/api/runs/{run_id}/scalars")
    def run_scalars(
        run_id: str,
        tags: Annotated[list[str] | None, Query()] = None,
        since_step: int = -1,
    ):
        return reader(get_run(run_id)).scalars(tags, since_step)

    @app.get("/api/runs/{run_id}/videos")
    def run_videos(run_id: str):
        return list_videos(Path(get_run(run_id).log_dir))

    @app.get("/api/runs/{run_id}/videos/{name}")
    def run_video(run_id: str, name: str):
        folder = (Path(get_run(run_id).log_dir) / "videos").resolve()
        path = (folder / name).resolve()
        # Only files directly in the run's videos folder
        if path.parent != folder or path.suffix != ".mp4" or not path.is_file():
            raise HTTPException(404, f"no video '{name}'")
        return FileResponse(path, media_type="video/mp4")

    """
    TensorBoard
    """

    @app.get(PATH_PREFIX, include_in_schema=False)
    def tensorboard_root():
        return RedirectResponse(f"{PATH_PREFIX}/")

    @app.api_route(
        f"{PATH_PREFIX}/{{path:path}}",
        methods=["GET", "POST", "PUT", "DELETE", "HEAD"],
        include_in_schema=False,
    )
    async def tensorboard_proxy(request: Request, path: str):
        return await tensorboard.forward(request, path)

    """
    The frontend
    """

    if (STATIC_DIR / "index.html").exists():
        app.mount(
            "/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets"
        )

        @app.get("/{path:path}", include_in_schema=False)
        def frontend(path: str):
            # Every other path is a page of the single-page app
            candidate = (STATIC_DIR / path).resolve()
            if path and candidate.is_file() and candidate.is_relative_to(STATIC_DIR):
                return FileResponse(candidate)
            return FileResponse(STATIC_DIR / "index.html")

    else:

        @app.get("/", include_in_schema=False)
        def frontend_missing():
            return HTMLResponse(
                "<h1>Genesis Forge Studio</h1><p>The frontend isn't built. Run "
                "<code>make studio</code>, or <code>make studio-dev</code> to develop it.</p>",
                status_code=503,
            )

    return app
