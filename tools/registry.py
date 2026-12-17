"""Turns plain functions into LangChain tools and wraps them with error handling + tracing.

Why a wrapper? The LLM must never crash the server. If a tool fails (wrong column, bad
parameter...), the wrapper returns {"status": "error", "message": ...} so the agent can read
the error, fix its call, and retry - exactly how a human analyst would.
"""
import json
import logging

from langchain_core.tools import StructuredTool

from tools import (algorithm_recommender, cleaning, correlation, dataset_info, duplicates, filtering, missing_values, planner,
                   python_analysis, statistics, visualization)
from tools.base import ToolContext
from utils.errors import AppError
from utils.serialization import jsonable

logger = logging.getLogger(__name__)

TOOL_MODULES = [planner, dataset_info, missing_values, duplicates, cleaning, statistics, correlation,
                visualization, filtering, python_analysis, algorithm_recommender]


def _make_tool(ctx: ToolContext, module) -> StructuredTool:
    def runner(**kwargs) -> str:
        try:
            payload = {"status": "success", **module.run(ctx, **kwargs)}
        except AppError as exc:
            payload = {"status": "error", "message": exc.message}
        except Exception as exc:  # never let a tool crash the agent loop
            logger.exception("Tool %s failed", module.NAME)
            payload = {"status": "error", "message": f"Unexpected error in {module.NAME}: {exc}"}
        text = json.dumps(jsonable(payload))
        args = jsonable(kwargs)
        ctx.trace.append({"tool": module.NAME, "arguments": args, "status": payload["status"],
                          "summary": (payload.get("message") or text)[:300]})
        if payload["status"] == "success" and module is not planner:
            ctx.session.log_analysis(module.NAME, args, text)
        return text

    return StructuredTool.from_function(func=runner, name=module.NAME, description=module.DESCRIPTION,
                                        args_schema=module.Args)


def build_tools(ctx: ToolContext) -> list[StructuredTool]:
    return [_make_tool(ctx, m) for m in TOOL_MODULES]
