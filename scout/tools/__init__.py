"""Tools the researcher can call. Each returns JSON text: ``{"results": [{title, url, text}]}``.

Tools raise :class:`ToolError` when they cannot help (network down, no results). LangGraph's
``ToolNode`` turns the exception into an error ``ToolMessage`` instead of crashing the graph,
and the ``record`` node then retries the step with a fallback tool.
"""

from scout.tools.base import FALLBACK_TOOL, ToolError, make_tools

__all__ = ["FALLBACK_TOOL", "ToolError", "make_tools"]
