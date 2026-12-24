"""The tools that ``mcp_server.py`` gives AI assistants, a class for each group of them."""

from .catalog import CatalogTools
from .code import CodeTools
from .experiments import ExperimentTools
from .runs import RunTools

#: Every group, in the order assistants see their tools
TOOL_GROUPS = (ExperimentTools, CatalogTools, CodeTools, RunTools)

__all__ = ["TOOL_GROUPS"]
