from contextlib import contextmanager
from typing import Iterator
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool
from src.config import get_settings


@contextmanager
def get_postgres_checkpointer() -> Iterator[PostgresSaver]:
    """
    Yields an initialized PostgresSaver backed by a psycopg ConnectionPool.
    Automatically creates checkpoint tables on first startup.
    """
    settings = get_settings()
    connection_kwargs = {
        "autocommit": True,
        "prepare_threshold": 0,
    }

    with ConnectionPool(
        conninfo=settings.postgres_uri,
        max_size=10,
        kwargs=connection_kwargs,
    ) as pool:
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        yield checkpointer
