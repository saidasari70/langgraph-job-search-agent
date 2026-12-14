from typing import Any
from langchain_core.tools import tool

JOBS_DB: dict[str, dict[str, Any]] = {
    "JOB-101": {
        "job_id": "JOB-101",
        "title": "Generative AI & Agentic Systems Engineer",
        "company": "NeuralHire Labs",
        "location": "Hyderabad (Hybrid)",
        "salary_lpa": "18 - 24 LPA",
        "required_skills": ["python", "langgraph", "langchain", "fastapi", "qdrant", "postgresql"],
        "preferred_skills": ["docker", "pydantic", "mcp"],
    },
    "JOB-102": {
        "job_id": "JOB-102",
        "title": "Senior NLP & Search Engineer",
        "company": "TalentGraph AI",
        "location": "Bengaluru (Remote)",
        "salary_lpa": "16 - 22 LPA",
        "required_skills": ["python", "distilbert", "qdrant", "mongodb", "fastapi"],
        "preferred_skills": ["airflow", "onnx", "rapidfuzz"],
    },
    "JOB-103": {
        "job_id": "JOB-103",
        "title": "Staff Rust Distributed Systems Engineer",
        "company": "CoreScale Infra",
        "location": "Pune",
        "salary_lpa": "30 - 40 LPA",
        "required_skills": ["rust", "kubernetes", "raft", "c++", "grpc"],
        "preferred_skills": ["ebpf", "linux-kernel"],
    },
}

CANDIDATE_PROFILE: dict[str, Any] = {
    "name": "Dasari Sai",
    "experience_years": 2.5,
    "skills": [
        "Python",
        "FastAPI",
        "LangGraph",
        "LangChain",
        "Qdrant",
        "MongoDB",
        "DistilBERT",
        "Pydantic",
        "Airflow",
        "RapidFuzz",
    ],
}

APPLICATIONS_LOG: list[dict[str, str]] = []


@tool
def search_jobs(keyword: str) -> list[dict[str, Any]]:
    """READ-ONLY: Search open jobs by role title, skill, or location keyword."""
    kw = keyword.strip().lower()
    matches = []
    for job in JOBS_DB.values():
        searchable = (
            f"{job['title']} {job['company']} {job['location']} "
            f"{' '.join(job['required_skills'])} {' '.join(job['preferred_skills'])}"
        ).lower()
        if kw in searchable:
            matches.append(
                {
                    "job_id": job["job_id"],
                    "title": job["title"],
                    "company": job["company"],
                    "location": job["location"],
                    "salary_lpa": job["salary_lpa"],
                }
            )
    return matches or [{"message": f"No jobs matched keyword '{keyword}'."}]


@tool
def get_job_details(job_id: str) -> dict[str, Any]:
    """READ-ONLY: Fetch full job description, salary, and required/preferred skills for a job_id."""
    return JOBS_DB.get(job_id.strip().upper(), {"error": f"Job ID '{job_id}' not found."})


@tool
def get_candidate_profile() -> dict[str, Any]:
    """READ-ONLY: Fetch the candidate's current resume skills and years of experience."""
    return CANDIDATE_PROFILE


def record_application(job_id: str, candidate_name: str, match_score: float) -> dict[str, str]:
    """Internal helper invoked ONLY after explicit human approval."""
    entry = {
        "job_id": job_id.upper(),
        "candidate": candidate_name,
        "match_score": f"{match_score:.1f}%",
        "status": "SUBMITTED",
    }
    APPLICATIONS_LOG.append(entry)
    return entry
