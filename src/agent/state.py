from typing import Annotated, Any, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Persistent state stored in PostgreSQL across graph steps and interrupts."""

    messages: Annotated[list[BaseMessage], add_messages]
    target_job_id: str | None
    match_report: dict[str, Any] | None
    approved: bool | None
    submission_receipt: dict[str, str] | None
