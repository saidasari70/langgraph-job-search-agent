# LangGraph Job Search Agent

Production LangGraph agent supporting:
1. **Tool Calling:** Dynamic job discovery (search_jobs, get_job_details, get_candidate_profile).
2. **Deterministic Skill Comparison:** Exact required & preferred skill gap scoring without LLM hallucination.
3. **Human Approval Interrupts:** interrupt() gate before submitting applications, backed by **PostgreSQL** (PostgresSaver) checkpointing.
4. **Execution Safeguards:** Enforced ecursion_limit and timeout boundaries.
