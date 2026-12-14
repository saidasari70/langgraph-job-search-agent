from unittest.mock import patch
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from src.agent.graph import build_job_search_graph
from src.agent.nodes import compute_deterministic_skill_match


def test_deterministic_skill_match_exact_scoring():
    report = compute_deterministic_skill_match(
        candidate_skills=["Python", "LangGraph", "FastAPI", "Qdrant", "Pydantic"],
        required_skills=["python", "langgraph", "fastapi", "qdrant", "postgresql"],
        preferred_skills=["pydantic", "mcp"],
    )
    assert report["match_score"] == 74.0
    assert report["matched_required"] == ["python", "langgraph", "fastapi", "qdrant"]
    assert report["missing_required"] == ["postgresql"]
    assert report["matched_preferred"] == ["pydantic"]
    assert report["missing_preferred"] == ["mcp"]


def test_human_approval_interrupt_and_resume_flow():
    memory = MemorySaver()
    graph = build_job_search_graph(checkpointer=memory)
    config = {"configurable": {"thread_id": "test-thread-1"}, "recursion_limit": 10}

    with patch("src.agent.nodes.ChatGoogleGenerativeAI") as mock_llm_cls:
        mock_llm = mock_llm_cls.return_value
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(
            content="Best role identified: JOB-101 at NeuralHire Labs."
        )

        graph.invoke({"messages": [HumanMessage(content="Match me to GenAI roles")]}, config)
        snapshot = graph.get_state(config)
        assert "human_approval" in snapshot.next
        assert snapshot.values["match_report"]["job_id"] == "JOB-101"

        final_state = graph.invoke(Command(resume="yes"), config)
        assert final_state["approved"] is True
        assert final_state["submission_receipt"]["status"] == "SUBMITTED"
        assert "JOB-101" in final_state["messages"][-1].content


def test_recursion_limit_safeguard_triggers_on_tool_loop():
    memory = MemorySaver()
    graph = build_job_search_graph(checkpointer=memory)
    config = {"configurable": {"thread_id": "test-loop-guard"}, "recursion_limit": 4}

    with patch("src.agent.nodes.ChatGoogleGenerativeAI") as mock_llm_cls:
        mock_llm = mock_llm_cls.return_value
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(
            content="",
            tool_calls=[{"name": "search_jobs", "args": {"keyword": "python"}, "id": "call_1"}],
        )

        with pytest.raises(GraphRecursionError):
            graph.invoke({"messages": [HumanMessage(content="Loop test")]}, config)
