"""The LangGraph workflow - the heart of the agent.

        START -> agent --(wants tools?)--> tools --> agent --> ... --> END
                    |
                    +--(no tool calls)--> END   (final answer)

 * `agent` node : the LLM reads the conversation and either answers or requests tool calls
 * `tools` node : LangGraph runs the requested tools and appends their results as ToolMessages
 * The loop repeats (observe -> reason -> act) until the LLM stops asking for tools.
"""
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_graph(llm_with_tools, tools):
    def agent_node(state: AgentState):
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    graph.add_edge("tools", "agent")
    return graph.compile()
