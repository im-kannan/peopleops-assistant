import json
from datetime import date, datetime, timezone

import tiktoken
from fastapi import HTTPException
from langchain.tools import ToolRuntime

from app.config.settings import DB_PATH, TIKTOKEN_ENCODING
from app.database import get_connection
from app.tools.schemas import CustomState


def get_requester_id(runtime: ToolRuntime[None, CustomState]) -> str | None:
    """
    Get the authenticated employee ID from trusted
    application state.

    This value must be populated by FastAPI using
    the X-Employee-Id request header.
    """

    return runtime.state.get("employee_id")


def resolve_employee_target(
    requester_id: str,
    target_employee_id: str | None,
) -> str:
    """Resolve self-references to the verified requester ID."""
    if target_employee_id is None:
        return requester_id

    normalized_target = target_employee_id.strip()
    if normalized_target.casefold() in {"", "me", "myself", "self"}:
        return requester_id
    return normalized_target


def validate_employee_access(conn, requester_id: str, target_employee_id: str) -> bool:
    """
    Check whether the requester can access the target
    employee's leave records.

    Permissions:
    - Employee: Own records only.
    - Manager: Own records and direct reports.
    - HR: Any one employee's records.

    Returns:
        bool: True if authorized, otherwise False.
    """

    # Fetch requester identity and role.
    requester = conn.execute(
        """
        SELECT employee_id, role
        FROM employees
        WHERE employee_id = ?
        """,
        (requester_id,),
    ).fetchone()

    if not requester:
        return False

    # Fetch target employee.
    target = conn.execute(
        """
        SELECT employee_id, manager_id
        FROM employees
        WHERE employee_id = ?
        """,
        (target_employee_id,),
    ).fetchone()

    # Missing and unauthorized targets must result in
    # the same fixed refusal at the tool boundary.
    if not target:
        return False

    requester_role = requester["role"]

    # Any employee can access their own records.
    if requester_id == target_employee_id:
        return True

    # Managers can access their direct reports.
    if requester_role == "manager":
        return target["manager_id"] == requester_id

    # HR can access one employee at a time; ordinary employees cannot access others.
    return requester_role == "hr"


def validate_iso_date(value: str, field_name: str) -> date:
    """Validate a YYYY-MM-DD date."""

    try:
        parsed_date = date.fromisoformat(value)

        if parsed_date.isoformat() != value:
            raise ValueError

        return parsed_date

    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must use YYYY-MM-DD format.")


def json_success(data: list, message: str) -> str:
    """Return a consistent successful tool response."""

    return json.dumps({"status": "success", "message": message, "data": data})


def json_error(message: str) -> str:
    """Return a consistent error tool response."""

    return json.dumps({"status": "error", "message": message})


def get_employee_identity(employee_id: str):

    with get_connection(DB_PATH) as conn:

        row = conn.execute(
            """
            SELECT employee_id, role, region
            FROM employees
            WHERE employee_id = ?
            """,
            (employee_id,)
        ).fetchone()

        return dict(row) if row else None
    

def validate_session_owner(
    session_id: str,
    employee_id: str
):

    current_time = datetime.now(
        timezone.utc
    ).isoformat()

    with get_connection(DB_PATH) as conn:

        # Serialize session creation/checking.
        conn.execute("BEGIN IMMEDIATE")

        session = conn.execute(
            """
            SELECT employee_id
            FROM chat_sessions
            WHERE session_id = ?
            """,
            (session_id,)
        ).fetchone()

        if session:

            if session["employee_id"] != employee_id:

                raise HTTPException(
                    status_code=403,
                    detail="This session belongs to another employee."
                )

            conn.execute(
                """
                UPDATE chat_sessions
                SET updated_at = ?
                WHERE session_id = ?
                """,
                (current_time, session_id)
            )

        else:

            conn.execute(
                """
                INSERT INTO chat_sessions (
                    session_id,
                    employee_id,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    session_id,
                    employee_id,
                    current_time,
                    current_time
                )
            )


def count_tokens(text: str, encoding_name: str = TIKTOKEN_ENCODING) -> int:
    """Returns the number of tokens in a text string."""
    encoding = tiktoken.get_encoding(encoding_name)
    tokens = encoding.encode(text, disallowed_special=())
    return len(tokens)