"""LangGraph StateGraph assembly for the HR data analyst."""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import AnalystNodes
from .state import AnalystState
from .tools import SnowflakeAnalystTools


def _route_after_context(state: AnalystState) -> str:
    return "error_handling" if state.get("error_code") else "understand_question"


def _route_after_selection(state: AnalystState) -> str:
    if state.get("error_code"):
        return "error_handling"
    if not state.get("selected_tool"):
        return "response"
    return "analysis"


def _route_after_analysis(state: AnalystState) -> str:
    return "error_handling" if state.get("error_code") else "response"


def build_graph(tools: SnowflakeAnalystTools | None = None, config=None, model=None, checkpointer=None):
    """Compile schema → structured plan → validated analysis → evidence response."""
    tools = tools or SnowflakeAnalystTools(config=config)
    nodes = AnalystNodes(tools=tools, config=config or tools.config, model=model)
    builder = StateGraph(AnalystState)
    builder.add_node("start_request", nodes.start_request)
    builder.add_node("dataset_context", nodes.dataset_context)
    builder.add_node("understand_question", nodes.understand_question)
    builder.add_node("tool_selection", nodes.tool_selection)
    builder.add_node("analysis", nodes.analysis)
    builder.add_node("response", nodes.response)
    builder.add_node("error_handling", nodes.error_handling)
    builder.add_edge(START, "start_request")
    builder.add_edge("start_request", "dataset_context")
    builder.add_conditional_edges("dataset_context", _route_after_context)
    builder.add_edge("understand_question", "tool_selection")
    builder.add_conditional_edges("tool_selection", _route_after_selection)
    builder.add_conditional_edges("analysis", _route_after_analysis)
    builder.add_edge("error_handling", "response")
    builder.add_edge("response", END)
    saver = checkpointer or InMemorySaver()
    return builder.compile(checkpointer=saver), saver
