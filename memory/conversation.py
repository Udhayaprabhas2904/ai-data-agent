"""Turns a Session into the list of messages sent to the LLM (the agent's 'memory')."""
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agent.prompts import build_system_prompt
from config.settings import get_settings
from memory.session import Session


def build_messages(session: Session, question: str) -> list[BaseMessage]:
    window = get_settings().history_window
    msgs: list[BaseMessage] = [SystemMessage(content=build_system_prompt(session))]
    for m in session.messages[-window:]:
        cls = HumanMessage if m["role"] == "user" else AIMessage
        msgs.append(cls(content=m["content"]))
    msgs.append(HumanMessage(content=question))
    return msgs
