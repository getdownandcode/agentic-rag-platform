"""Optional server-side audit history for validated chat responses."""

from agentic_rag.models import AnswerEvent, ChatRequest


def record_turn(database_url: str, request: ChatRequest, response: AnswerEvent) -> None:
    import psycopg
    from psycopg.types.json import Jsonb

    with psycopg.connect(
        database_url, connect_timeout=5, options="-c statement_timeout=5000"
    ) as connection:
        connection.execute(
            """
            INSERT INTO chat_history (question, company, year, response)
            VALUES (%s, %s, %s, %s)
            """,
            (
                request.question,
                request.company,
                request.year,
                Jsonb(response.model_dump(mode="json")),
            ),
        )
