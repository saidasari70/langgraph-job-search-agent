from typing import Literal
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.nodes import (
    TOOLS,
    agent_node,
    compare_skills_node,
    human_approval_node,
    submit_application_node,
)
from src.agent.state import AgentState


def route_after_agent(state: AgentState) -> Literal["tools", "compare_skills", "__end__"]:
    """Routes to ToolNode if tool_calls exist; otherwise runs deterministic skill comparison if a job was selected."""
    next_step = tools_condition(state)
    if next_step == "tools":
        return "tools"
    if state.get("target_job_id"):
        return "compare_skills"
    return "__end__"


def build_job_search_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Compiles the LangGraph job search workflow with optional PostgreSQL checkpointing."""
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(TOOLS))
    workflow.add_node("compare_skills", compare_skills_node)
    workflow.add_node("human_approval", human_approval_node)
    workflow.add_node("submit_application", submit_application_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "compare_skills": "compare_skills",
            "__end__": END,
        },
    )
    workflow.add_edge("tools", "agent")
    workflow.add_edge("compare_skills", "human_approval")
    workflow.add_edge("human_approval", "submit_application")
    workflow.add_edge("submit_application", END)

    return workflow.compile(checkpointer=checkpointer)
