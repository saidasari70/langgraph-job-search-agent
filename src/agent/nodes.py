import re
from typing import Any
from langchain_core.messages import AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt

from src.agent.state import AgentState
from src.config import get_settings
from src.tools.job_tools import (
    CANDIDATE_PROFILE,
    JOBS_DB,
    get_candidate_profile,
    get_job_details,
    record_application,
    search_jobs,
)

TOOLS = [search_jobs, get_job_details, get_candidate_profile]

SYSTEM_PROMPT = (
    "You are a precise Job Search & Career Matching Assistant for Dasari Sai. "
    "Use search_jobs, get_job_details, and get_candidate_profile to look up openings "
    "and requirements. Never guess job IDs or skills. Once you identify the best matching "
    "job_id for the user's request, clearly state the Job ID (e.g., JOB-101) in your response "
    "so the deterministic skill matcher and human approval gate can run."
)


def compute_deterministic_skill_match(
    candidate_skills: list[str],
    required_skills: list[str],
    preferred_skills: list[str],
) -> dict[str, Any]:
    """
    Pure deterministic set-intersection scorer (no LLM involvement).
    Weights: 80% required skills + 20% preferred skills.
    """
    cand_norm = {s.strip().lower() for s in candidate_skills}
    req_norm = [s.strip().lower() for s in required_skills]
    pref_norm = [s.strip().lower() for s in preferred_skills]

    matched_req = [s for s in req_norm if s in cand_norm]
    missing_req = [s for s in req_norm if s not in cand_norm]
    matched_pref = [s for s in pref_norm if s in cand_norm]
    missing_pref = [s for s in pref_norm if s not in cand_norm]

    req_ratio = (len(matched_req) / len(req_norm)) if req_norm else 1.0
    pref_ratio = (len(matched_pref) / len(pref_norm)) if pref_norm else 1.0
    weighted_score = round((req_ratio * 80.0) + (pref_ratio * 20.0), 1)

    return {
        "match_score": weighted_score,
        "matched_required": matched_req,
        "missing_required": missing_req,
        "matched_preferred": matched_pref,
        "missing_preferred": missing_pref,
    }


def agent_node(state: AgentState) -> dict[str, Any]:
    """LLM reasoning & tool-calling node with explicit request timeout safeguard."""
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.model_name,
        google_api_key=settings.google_api_key,
        temperature=0.0,
        timeout=settings.llm_timeout_seconds,
        max_retries=2,
    ).bind_tools(TOOLS)

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)

    # Extract JOB-XXX if mentioned in the assistant's text so downstream nodes know which job to score
    detected_job_id = state.get("target_job_id")
    if isinstance(response.content, str):
        match = re.search(r"\bJOB-\d+\b", response.content.upper())
        if match:
            detected_job_id = match.group(0)

    return {
        "messages": [response],
        "target_job_id": detected_job_id,
    }


def compare_skills_node(state: AgentState) -> dict[str, Any]:
    """Runs deterministic skill comparison once the LLM finishes tool calls and selects a job."""
    job_id = state.get("target_job_id")
    if not job_id or job_id not in JOBS_DB:
        return {"match_report": None}

    job = JOBS_DB[job_id]
    report = compute_deterministic_skill_match(
        candidate_skills=CANDIDATE_PROFILE["skills"],
        required_skills=job["required_skills"],
        preferred_skills=job["preferred_skills"],
    )
    report["job_id"] = job_id
    report["job_title"] = job["title"]
    report["company"] = job["company"]
    return {"match_report": report}


def human_approval_node(state: AgentState) -> dict[str, Any]:
    """
    Human-in-the-loop interrupt gate: pauses graph execution, persists state to PostgreSQL,
    and waits for explicit human approval (True / False) before submitting an application.
    """
    report = state.get("match_report")
    if not report:
        return {"approved": False}

    decision = interrupt(
        {
            "action": "APPROVE_JOB_APPLICATION",
            "job_id": report["job_id"],
            "job_title": report["job_title"],
            "company": report["company"],
            "deterministic_match_score": report["match_score"],
            "missing_required_skills": report["missing_required"],
            "prompt": f"Approve submitting application to {report['company']} ({report['job_id']})? [yes/no]",
        }
    )

    is_approved = str(decision).strip().lower() in {"y", "yes", "true", "approve", "1"}
    return {"approved": is_approved}


def submit_application_node(state: AgentState) -> dict[str, Any]:
    """Finalizes application submission if approved, otherwise records cancellation."""
    report = state.get("match_report")
    if state.get("approved") and report:
        receipt = record_application(
            job_id=report["job_id"],
            candidate_name=CANDIDATE_PROFILE["name"],
            match_score=report["match_score"],
        )
        msg = (
            f"Application SUBMITTED for {report['job_title']} at {report['company']} "
            f"({report['job_id']}) with deterministic match score {report['match_score']}%."
        )
        return {
            "submission_receipt": receipt,
            "messages": [AIMessage(content=msg)],
        }

    cancel_msg = "Application submission cancelled by user during human approval review."
    return {
        "submission_receipt": {"status": "CANCELLED"},
        "messages": [AIMessage(content=cancel_msg)],
    }
