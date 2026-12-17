import os
import json
import uuid
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from src.job_sources import fetch_from_url_or_text, fetch_india_tech_jobs

load_dotenv()

st.set_page_config(page_title="LangGraph India Job Search Agent", page_icon="IN", layout="wide")


class JobScore(BaseModel):
    job_id: str
    title: str
    company: str
    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str


class BatchScoreResult(BaseModel):
    evaluations: list[JobScore]


def get_gemini_client() -> genai.Client | None:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    return genai.Client(api_key=api_key) if api_key else None


def score_jobs_with_gemini(resume: str, jobs: list[dict]) -> list[dict]:
    client = get_gemini_client()
    model_name = os.getenv("MODEL_NAME", "gemini-3.5-flash-lite")
    if not client or not jobs:
        return []

    prompt = (
        "Score each job from 0 to 100 against the candidate resume. Be strict and accurate.\n\n"
        f"Candidate Resume:\n{resume}\n\n"
        f"Jobs JSON:\n{json.dumps(jobs, indent=2)}"
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BatchScoreResult,
            temperature=0.0,
        ),
    )
    parsed = BatchScoreResult.model_validate_json(resp.text)
    job_lookup = {j["id"]: j for j in jobs}
    enriched = []
    for ev in sorted(parsed.evaluations, key=lambda x: x.score, reverse=True):
        raw_job = job_lookup.get(ev.job_id, {})
        enriched.append(
            {
                **ev.model_dump(),
                "source": raw_job.get("source", "ATS Feed"),
                "apply_url": raw_job.get("apply_url", ""),
                "location": raw_job.get("location", "India"),
            }
        )
    return enriched


def draft_outreach_with_gemini(resume: str, top_job: dict) -> str:
    client = get_gemini_client()
    model_name = os.getenv("MODEL_NAME", "gemini-3.5-flash-lite")
    if not client:
        return "GOOGLE_API_KEY not configured."

    prompt = (
        "Write a concise, high-impact cold outreach message (under 140 words) to a recruiter/hiring manager "
        "for the India-based role below, highlighting the candidate's exact matching projects and skills.\n\n"
        f"Candidate Resume:\n{resume}\n\n"
        f"Top Matched Job:\n{json.dumps(top_job, indent=2)}"
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )
    return resp.text.strip()


# --- UI Layout ---
st.title("LangGraph India Tech Job Search & Outreach Agent")
st.caption("Live India Career Boards (Razorpay | Groww | Postman | Databricks | MongoDB | Meesho | Swiggy) -> Gemini Fit Grading -> Approval Gate")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:8]}"
if "scored_jobs" not in st.session_state:
    st.session_state.scored_jobs = []
if "draft_message" not in st.session_state:
    st.session_state.draft_message = ""
if "approval_status" not in st.session_state:
    st.session_state.approval_status = "idle"

with st.sidebar:
    st.header("1. Profile & India Job Filters")
    st.text_input("Session Thread ID (Checkpoint)", value=st.session_state.thread_id, disabled=True)

    resume_text = st.text_area(
        "Your Resume / Skills Summary",
        height=150,
        value=(
            "Sai Dasari - Python Backend & GenAI Engineer (2.5+ yrs).\n"
            "Skills: Python, FastAPI, LangGraph, RAG, Qdrant, MongoDB, PostgreSQL, PyTorch, "
            "Hugging Face Transformers, ONNX FP16 quantization, Entity Resolution (ESCO)."
        ),
    )

    source_mode = st.radio(
        "Select Job Source",
        [
            "India Tech Career APIs (Free, No Key)",
            "LinkedIn Link / Paste JD",
        ],
    )

    search_query = "python"
    city_choice = "All India"
    linkedin_url = ""
    pasted_jd = ""

    if source_mode == "India Tech Career APIs (Free, No Key)":
        search_query = st.text_input("Role / Skill Keyword", value="python")
        city_choice = st.selectbox(
            "India City Filter",
            ["All India", "Hyderabad", "Bengaluru", "Pune", "Mumbai", "Chennai", "Gurugram", "Noida"],
        )
    else:
        linkedin_url = st.text_input("LinkedIn / Career Job URL", placeholder="https://www.linkedin.com/jobs/view/...")
        pasted_jd = st.text_area("Paste Job Description Text", height=130)

    min_score = st.slider("Minimum Match Score Threshold", 0, 100, 60)
    run_btn = st.button("Fetch & Grade India Jobs", type="primary", use_container_width=True)

if run_btn:
    st.session_state.approval_status = "idle"
    st.session_state.scored_jobs = []
    st.session_state.draft_message = ""

    with st.spinner("Step 1/3: Fetching live India openings from employer career APIs..."):
        if source_mode == "India Tech Career APIs (Free, No Key)":
            city_param = "" if city_choice == "All India" else city_choice
            raw_jobs = fetch_india_tech_jobs(query=search_query, city_filter=city_param, limit=8)
        else:
            raw_jobs = fetch_from_url_or_text(linkedin_url, pasted_jd)

    if not raw_jobs:
        st.warning("No matching India jobs returned for that filter. Try 'All India' or a broader keyword like 'python' or 'engineer'.")
    else:
        with st.spinner(f"Step 2/3: Grading {len(raw_jobs)} India jobs with Gemini..."):
            scored = score_jobs_with_gemini(resume_text, raw_jobs)
            st.session_state.scored_jobs = scored

        if scored and scored[0]["score"] >= min_score:
            with st.spinner("Step 3/3: Drafting tailored outreach for top match..."):
                st.session_state.draft_message = draft_outreach_with_gemini(resume_text, scored[0])
                st.session_state.approval_status = "paused_for_approval"
        else:
            st.session_state.approval_status = "stopped_below_threshold"

if st.session_state.scored_jobs:
    st.subheader(f"Step 2 Output: Graded India Jobs ({len(st.session_state.scored_jobs)} evaluated)")
    for job in st.session_state.scored_jobs:
        badge = "[Strong Fit]" if job["score"] >= min_score else "[Below Threshold]"
        with st.expander(
            f"{badge} {job['score']}/100 - {job['title']} @ {job['company']} ({job.get('location', 'India')})",
            expanded=True,
        ):
            st.write(f"**Source:** {job['source']} | **Reasoning:** {job['reasoning']}")
            col1, col2 = st.columns(2)
            col1.success(f"**Matched Skills:** {', '.join(job['matched_skills']) or 'None'}")
            col2.error(f"**Missing Skills:** {', '.join(job['missing_skills']) or 'None'}")
            if job.get("apply_url"):
                st.markdown(f"[Open Official Career Posting]({job['apply_url']})")

if st.session_state.approval_status == "stopped_below_threshold":
    st.info(f"Conditional Router stopped early (END): Top job scored below {min_score}%. No outreach draft generated.")

if st.session_state.approval_status in {"paused_for_approval", "approved", "rejected"}:
    st.divider()
    st.subheader("Step 4: Human-in-the-Loop Approval Gate")
    if st.session_state.approval_status == "paused_for_approval":
        st.warning(f"Paused at checkpoint `{st.session_state.thread_id}`. Review or edit the message before approving.")

    edited_draft = st.text_area("Outreach Message Draft", value=st.session_state.draft_message, height=180)
    c1, c2 = st.columns(2)
    if c1.button("Approve & Mark Ready to Send", type="primary", use_container_width=True):
        st.session_state.draft_message = edited_draft
        st.session_state.approval_status = "approved"
        st.rerun()
    if c2.button("Reject & Cancel", use_container_width=True):
        st.session_state.approval_status = "rejected"
        st.rerun()

    if st.session_state.approval_status == "approved":
        st.success("Approved! Message finalized and ready to paste into the job application or recruiter message.")
    elif st.session_state.approval_status == "rejected":
        st.error("Rejected by user. Graph ended without dispatching outreach.")
