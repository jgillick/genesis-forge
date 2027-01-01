"""Tools for the catalog: everything a spec can name."""

from __future__ import annotations

from typing import Literal

from fastapi import HTTPException
from mcp.server.mcpserver.exceptions import ToolError

from genesis_forge.spec import Registry
from genesis_forge.spec.registry import ConditionInfo, ManagerInfo

from .tool_group import EDITS, ToolGroup, tool

# What search_catalog can search in
Category = Literal[
    "manager",
    "reward",
    "termination",
    "observation",
    "event",
    "duration_event",
    "curriculum",
    "condition",
    "sensor",
    "pattern",
    "subterrain",
    "value",
    "morph",
    "option",
]


class CatalogTools(ToolGroup):
    """Searching the catalog, and describing what is in it."""

    @tool(EDITS)
    def search_catalog(
        self,
        query: str = "",
        category: Category | None = None,
        experiment: str | None = None,
    ) -> list[dict]:
        """
        Search what a spec can use, by words in its name, documentation or tags (like
        "posture", "contact" or "gait"): managers, MDP functions, sensors and their ray
        patterns, subterrains, value classes ($obj), robot file formats (morph) and
        simulation options. An empty query lists everything in the category. Give a spec
        experiment to include its own functions and imports. Use describe for an entry's
        settings. What's deprecated is left out. "event" also finds the "duration_event"
        ones, which last and only run on_interval. "curriculum" functions change the
        environment as training goes on, and a "condition" decides when one runs. A
        "condition" named after a manager class, like "VelocityCommandManager.when_stopped", is
        for the "when" of a reward or termination instead. Write it as a $ref, with the
        manager's id in place of its class.
        """
        catalog = self._catalog_for(experiment)
        categories = self._searched_categories(category)
        words = query.lower().split()
        found = []
        for entry in self._entries(catalog):
            if category is not None and entry["category"] not in categories:
                continue
            searched = [entry["name"], entry["doc"], *entry.get("tags", [])]
            text = " ".join(searched).lower()
            has_every_word = all(word in text for word in words)
            if has_every_word:
                found.append(entry)
        return found

    @tool(EDITS)
    def describe(self, name: str, experiment: str | None = None) -> dict:
        """
        Anything from the catalog, by the name search_catalog gives, or "TerrainLayout" for
        scene.terrain's options: what it's for, and each of its settings with its JSON schema,
        its default and whether it's required. A setting with "x-ref" in its schema takes a
        {"$ref": ...} to one of those kinds.
        """
        catalog = self._catalog_for(experiment)
        tables = {
            **self._tables(catalog),
            "function": catalog.functions,
            "terrain_layout": {"TerrainLayout": catalog.terrain_layout},
            "condition": self._manager_conditions(catalog),
        }
        for kind, entries in tables.items():
            if name in entries:
                return {"name": name, "kind": kind, **entries[name].to_dict()}
        raise ToolError(f"there's nothing named '{name}' in the catalog")

    def _catalog_for(self, experiment_id: str | None) -> Registry:
        """The catalog a spec can use: the built-in one, plus its imports and its own modules."""
        if experiment_id is None:
            return self.studio.registry([])
        imports = self.studio.read_spec(experiment_id)["spec"].get("imports", [])
        modules = self.studio.code_files(experiment_id).modules()
        try:
            return self.studio.registry([*imports, *modules], experiment_id)
        except HTTPException:
            # The workspace isn't trusted
            raise
        except Exception as error:
            # The modules can raise anything when they're imported
            raise ToolError(f"{type(error).__name__}: {error}") from error

    @staticmethod
    def _tables(catalog: Registry) -> dict[str, dict[str, ManagerInfo]]:
        """What a catalog lists besides functions, which have categories of their own."""
        return {
            "manager": catalog.managers,
            "sensor": catalog.sensors,
            "pattern": catalog.patterns,
            "subterrain": catalog.subterrains,
            "value": catalog.values,
            "morph": catalog.morphs,
            "option": catalog.options,
        }

    @staticmethod
    def _manager_conditions(catalog: Registry) -> dict[str, ConditionInfo]:
        """The conditions that managers make, by the manager's class and the method."""
        return {
            f"{name}.{method}": condition
            for name, manager in catalog.managers.items()
            if not manager.deprecated
            for method, condition in manager.conditions.items()
        }

    @classmethod
    def _entries(cls, catalog: Registry) -> list[dict]:
        """Everything in a catalog that isn't deprecated, as search_catalog returns it."""
        entries = [
            {"name": name, "category": kind, "doc": info.doc}
            for kind, table in cls._tables(catalog).items()
            for name, info in table.items()
            if not info.deprecated
        ]
        entries += [
            {
                "name": name,
                "category": info.category,
                "doc": info.doc,
                "tags": info.tags,
            }
            for name, info in catalog.functions.items()
            if not info.deprecated
        ]
        entries += [
            {"name": name, "category": "condition", "doc": condition.doc}
            for name, condition in cls._manager_conditions(catalog).items()
        ]
        return entries

    @staticmethod
    def _searched_categories(category: Category | None) -> set[str | None]:
        """The entries' categories that a search in ``category`` finds."""
        if category == "event":
            return {"event", "duration_event"}
        if category in ("reward", "termination", "observation", "condition"):
            # Your own rewards, terminations, observations and conditions can't be told apart,
            # so their category is "any". They're found under all of these.
            return {category, "any"}
        return {category}
