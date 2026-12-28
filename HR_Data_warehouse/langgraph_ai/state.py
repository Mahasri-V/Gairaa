"""Typed state passed between the analyst graph nodes."""

from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class AnalystState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    batch_id: str
    conversation_id: str
    intent: str
    column: str
    analysis_plan: dict[str, Any]
    previous_analysis_plan: dict[str, Any]
    pending_question: str
    selected_tool: str
    dataset_context: dict[str, Any]
    supporting_data: dict[str, Any]
    answer: str
    error_code: str
    error_message: str
    previous_intent: str
    model_status: str
