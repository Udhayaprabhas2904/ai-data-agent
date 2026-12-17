"""Runs one user question through the agent and packages the response."""
import logging

from langgraph.errors import GraphRecursionError

from agent.graph import build_graph
from agent.llm import get_llm
from config.settings import get_settings
from memory.conversation import build_messages
from memory.session import Session
from memory.store import session_store
from schemas.agent import AnalyzeResponse, ToolCallTrace
from tools.base import ToolContext
from tools.registry import build_tools
from utils.errors import AppError

logger = logging.getLogger(__name__)


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "")


def run_agent(session: Session, question: str, llm=None) -> AnalyzeResponse:
    settings = get_settings()
    llm = llm or get_llm()
    with session.run_lock:  # one question at a time per session (a separate lock from data changes,
        # because tools run in worker threads and take session.lock themselves)
        session.turn += 1
        ctx = ToolContext(session=session, charts_dir=settings.charts_dir)
        tools = build_tools(ctx)
        graph = build_graph(llm.bind_tools(tools), tools)
        messages = build_messages(session, question)
        try:
            result = graph.invoke({"messages": messages},
                                  {"recursion_limit": settings.agent_max_iterations * 2 + 2})
            answer = _text(result["messages"][-1].content).strip() or "I could not produce an answer."
        except GraphRecursionError:
            answer = ("I stopped because this request needed more steps than allowed "
                      f"({settings.agent_max_iterations}). Please split it into smaller questions.")
        except AppError:
            raise
        except Exception as exc:
            logger.exception("Agent run failed")
            raise AppError(f"The AI model or agent failed: {exc}", 502) from exc

        session.add_message("user", question)
        session.add_message("assistant", answer)
        session_store.persist_history(session)

    return AnalyzeResponse(
        session_id=session.session_id, question=question, answer=answer, plan=ctx.plan,
        tool_calls=[ToolCallTrace(tool=t["tool"], arguments=t["arguments"], status=t["status"], summary=t["summary"])
                    for t in ctx.trace],
        charts=ctx.charts)
