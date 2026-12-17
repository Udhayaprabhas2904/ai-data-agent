"""A scripted chat model so we can test the whole agent loop offline (no Groq key needed)."""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr


def call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c_{name}", "type": "tool_call"}])


class ScriptedChatModel(BaseChatModel):
    script: list
    _i: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self.script[min(self._i, len(self.script) - 1)]
        self._i += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])
