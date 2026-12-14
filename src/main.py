import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from src.agent.graph import build_job_search_graph
from src.config import get_settings
from src.db.checkpointer import get_postgres_checkpointer


def invoke_with_timeout(graph, payload, config: dict, timeout_seconds: float):
    """Safeguard 2: Enforces a hard wall-clock timeout around graph execution."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(graph.invoke, payload, config)
        try:
            return future.result(timeout=timeout_seconds)
        except FuturesTimeoutError as exc:
            raise TimeoutError(
                f"Graph execution exceeded timeout safeguard of {timeout_seconds}s."
            ) from exc


def run_cli() -> None:
    settings = get_settings()
    thread_id = f"job-session-{uuid.uuid4().hex[:8]}"

    # Safeguard 1: Explicit recursion_limit passed in RunnableConfig
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": settings.graph_recursion_limit,
    }

    print(f"=== LangGraph Job Search Agent (thread_id={thread_id}) ===")
    user_query = input(
        "Enter your job search request (or press Enter for default): "
    ).strip()
    if not user_query:
        user_query = "Find LangGraph or GenAI roles in Hyderabad, compare my skills, and prepare my application."

    with get_postgres_checkpointer() as checkpointer:
        graph = build_job_search_graph(checkpointer=checkpointer)

        try:
            result = invoke_with_timeout(
                graph=graph,
                payload={"messages": [HumanMessage(content=user_query)]},
                config=config,
                timeout_seconds=settings.graph_timeout_seconds,
            )
        except GraphRecursionError:
            print(f"[SAFEGUARD TRIGGERED] Stopped at recursion_limit={settings.graph_recursion_limit}.")
            return
        except TimeoutError as err:
            print(f"[SAFEGUARD TRIGGERED] {err}")
            return

        # Inspect PostgreSQL checkpoint state to see if execution paused at human_approval interrupt
        snapshot = graph.get_state(config)
        if snapshot.next and "human_approval" in snapshot.next:
            interrupt_payload = snapshot.tasks[0].interrupts[0].value
            print("\n--- HUMAN APPROVAL INTERRUPT ---")
            for k, v in interrupt_payload.items():
                print(f"  {k}: {v}")

            decision = input("\nApprove application submission? (yes/no): ").strip()
            resumed = invoke_with_timeout(
                graph=graph,
                payload=Command(resume=decision),
                config=config,
                timeout_seconds=settings.graph_timeout_seconds,
            )
            print("\n--- FINAL AGENT RESPONSE ---")
            print(resumed["messages"][-1].content)
        else:
            print("\n--- FINAL AGENT RESPONSE ---")
            print(result["messages"][-1].content)


if __name__ == "__main__":
    run_cli()
