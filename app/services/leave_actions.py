import json
import sqlite3
import uuid
from datetime import date, datetime, timezone
from typing import Any

from app.config import settings
from app.database import get_connection

ROLE_ACCESS = {
    "employee": {"all"},
    "manager": {"all", "managers"},
    "hr": {"all", "managers", "hr"},
}
LEAVE_TYPES = {"annual", "sick"}


def ensure_pending_leave_actions_table(db_path: str) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_leave_actions (
                session_id TEXT PRIMARY KEY,
                employee_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                args_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def _insert_pending_action(
    conn: sqlite3.Connection,
    session_id: str,
    employee_id: str,
    tool_name: str,
    args: dict[str, Any],
) -> None:
    conn.execute(
        """
        INSERT INTO pending_leave_actions (
            session_id, employee_id, tool_name, args_json, created_at
        ) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(session_id) DO UPDATE SET
            employee_id = excluded.employee_id,
            tool_name = excluded.tool_name,
            args_json = excluded.args_json,
            created_at = excluded.created_at
        """,
        (
            session_id,
            employee_id,
            tool_name,
            json.dumps(args, sort_keys=True),
            datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),
        ),
    )


def get_pending_leave_action(
    db_path: str,
    session_id: str,
    employee_id: str,
) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT tool_name, args_json
            FROM pending_leave_actions
            WHERE session_id = ? AND employee_id = ?
            """,
            (session_id, employee_id),
        ).fetchone()
    if not row:
        return None
    return {
        "tool_name": row["tool_name"],
        "args": json.loads(row["args_json"]),
    }


def discard_pending_leave_action(
    db_path: str,
    session_id: str,
    employee_id: str,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            DELETE FROM pending_leave_actions
            WHERE session_id = ? AND employee_id = ?
            """,
            (session_id, employee_id),
        )


def _parse_leave_dates(
    leave_type: str,
    start_date: str,
    end_date: str,
    today: str,
) -> tuple[date | None, date | None, str | None]:
    if leave_type not in LEAVE_TYPES:
        return None, None, "Leave type must be annual or sick."
    try:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
        current_date = date.fromisoformat(today)
    except (TypeError, ValueError):
        return None, None, "Leave dates must use YYYY-MM-DD format."
    if start.isoformat() != start_date or end.isoformat() != end_date:
        return None, None, "Leave dates must use YYYY-MM-DD format."
    if start.year != 2026 or end.year != 2026:
        return None, None, "Leave dates must both be in 2026."
    if start < current_date:
        return None, None, "Leave start date must be today or later."
    if end < start:
        return None, None, "Leave end date must be on or after the start date."
    return start, end, None


def _public_holidays_for_range(
    conn: sqlite3.Connection,
    region: str,
    role: str,
    start: date,
    end: date,
) -> set[date]:
    allowed_access = ROLE_ACCESS.get(role.casefold())
    if allowed_access is None:
        raise ValueError("The requester role has no holiday-calendar access.")

    source_rows = conn.execute(
        """
        SELECT doc_id, metadata_json, calendar_years_json
        FROM holiday_calendar_sources
        """
    ).fetchall()
    holiday_rows = conn.execute(
        """
        SELECT doc_id, region, holiday_date
        FROM public_holidays
        WHERE region IN (?, 'GLOBAL')
          AND holiday_date BETWEEN ? AND ?
        """,
        (region.upper(), start.isoformat(), end.isoformat()),
    ).fetchall()
    year_rows = conn.execute(
        """
        SELECT DISTINCT doc_id, substr(holiday_date, 1, 4) AS calendar_year
        FROM public_holidays
        """
    ).fetchall()

    years_by_doc: dict[str, set[int]] = {}
    for row in year_rows:
        years_by_doc.setdefault(row["doc_id"], set()).add(
            int(row["calendar_year"])
        )
    holidays_by_doc: dict[str, set[date]] = {}
    for row in holiday_rows:
        holidays_by_doc.setdefault(row["doc_id"], set()).add(
            date.fromisoformat(row["holiday_date"])
        )

    eligible_sources = []
    for row in source_rows:
        metadata = json.loads(row["metadata_json"])
        regions = {value.upper() for value in metadata["regions"]}
        if not regions.intersection({region.upper(), "GLOBAL"}):
            continue
        if metadata["access_level"] not in allowed_access:
            continue
        eligible_sources.append(
            (
                row["doc_id"],
                regions,
                date.fromisoformat(metadata["effective_date"]),
                set(json.loads(row["calendar_years_json"]))
                or years_by_doc.get(row["doc_id"], set()),
            )
        )

    holidays: set[date] = set()
    current = start
    while current <= end:
        if current.weekday() < 5:
            candidates = [
                (doc_id, regions, effective_date)
                for doc_id, regions, effective_date, calendar_years
                in eligible_sources
                if current.year in calendar_years and effective_date <= current
            ]
            if not candidates:
                raise ValueError(
                    "No applicable public holiday calendar is available for "
                    f"{region.upper()} in {current.year}."
                )

            priority = max(
                (
                    int(region.upper() in regions),
                    effective_date.toordinal(),
                )
                for _, regions, effective_date in candidates
            )
            winners = {
                doc_id
                for doc_id, regions, effective_date in candidates
                if (
                    int(region.upper() in regions),
                    effective_date.toordinal(),
                )
                == priority
            }
            holiday_votes = {
                current in holidays_by_doc.get(doc_id, set())
                for doc_id in winners
            }
            if len(holiday_votes) > 1:
                raise ValueError(
                    "Applicable holiday calendars conflict for "
                    f"{current.isoformat()}; contact HR before applying."
                )
            if holiday_votes == {True}:
                holidays.add(current)
        current = date.fromordinal(current.toordinal() + 1)
    return holidays


def calculate_working_days(
    conn: sqlite3.Connection,
    region: str,
    role: str,
    start: date,
    end: date,
) -> int:
    holidays = _public_holidays_for_range(conn, region, role, start, end)
    current = start
    working_days = 0
    while current <= end:
        if current.weekday() < 5 and current not in holidays:
            working_days += 1
        current = date.fromordinal(current.toordinal() + 1)
    return working_days


def _validate_application(
    conn: sqlite3.Connection,
    employee_id: str,
    leave_type: str,
    start_date: str,
    end_date: str,
    today: str,
) -> tuple[dict[str, Any] | None, str | None]:
    start, end, error = _parse_leave_dates(
        leave_type,
        start_date,
        end_date,
        today,
    )
    if error:
        return None, error
    if start is None or end is None:
        raise RuntimeError("Validated leave dates were not returned.")

    requester = conn.execute(
        "SELECT region, role FROM employees WHERE employee_id = ?",
        (employee_id,),
    ).fetchone()
    if not requester:
        return None, "Unable to verify the requesting employee."

    try:
        working_days = calculate_working_days(
            conn,
            requester["region"],
            requester["role"],
            start,
            end,
        )
    except ValueError as exc:
        return None, str(exc)
    if working_days == 0:
        return None, "The requested range contains no working days."

    balance = conn.execute(
        """
        SELECT balance_days
        FROM leave_balances
        WHERE employee_id = ? AND leave_type = ?
        """,
        (employee_id, leave_type),
    ).fetchone()
    if not balance:
        return None, f"No {leave_type} leave balance record was found."
    if working_days > balance["balance_days"]:
        return None, (
            f"The request needs {working_days} working days, but the current "
            f"{leave_type} balance is {balance['balance_days']:g} days."
        )

    overlap = conn.execute(
        """
        SELECT request_id
        FROM leave_requests
        WHERE employee_id = ?
          AND status IN ('pending', 'approved')
          AND start_date <= ?
          AND end_date >= ?
        LIMIT 1
        """,
        (employee_id, end.isoformat(), start.isoformat()),
    ).fetchone()
    if overlap:
        return None, "The requested dates overlap an existing pending or approved leave request."

    return {
        "leave_type": leave_type,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "working_days": working_days,
    }, None


def propose_leave_application(
    db_path: str,
    session_id: str,
    employee_id: str,
    leave_type: str,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    args = {
        "leave_type": leave_type,
        "start_date": start_date,
        "end_date": end_date,
    }
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        proposal, error = _validate_application(
            conn,
            employee_id,
            leave_type,
            start_date,
            end_date,
            settings.APP_TODAY,
        )
        if error:
            return {"status": "error", "message": error}
        if proposal is None:
            raise RuntimeError("Leave application validation returned no result.")
        _insert_pending_action(
            conn,
            session_id,
            employee_id,
            "apply_leave",
            args,
        )
    return {
        "status": "pending_confirmation",
        "message": (
            f"Please confirm {proposal['leave_type']} leave from "
            f"{proposal['start_date']} to {proposal['end_date']} "
            f"({proposal['working_days']} working days)."
        ),
        "data": proposal,
    }


def _validate_cancellation(
    conn: sqlite3.Connection,
    employee_id: str,
    request_id: str,
    today: str,
) -> tuple[dict[str, Any] | None, str | None]:
    row = conn.execute(
        """
        SELECT request_id, leave_type, start_date, end_date, working_days, status
        FROM leave_requests
        WHERE request_id = ? AND employee_id = ?
        """,
        (request_id, employee_id),
    ).fetchone()
    if not row:
        return None, "No leave request was found with that request ID."
    if row["status"] not in {"pending", "approved"}:
        return None, "Only pending or approved leave requests can be cancelled."
    try:
        start = date.fromisoformat(row["start_date"])
        current_date = date.fromisoformat(today)
    except ValueError:
        return None, "The stored leave request has an invalid date."
    if start <= current_date:
        return None, "Only leave requests starting after today can be cancelled."
    return dict(row), None


def propose_leave_cancellation(
    db_path: str,
    session_id: str,
    employee_id: str,
    request_id: str,
) -> dict[str, Any]:
    args = {"request_id": request_id}
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        proposal, error = _validate_cancellation(
            conn,
            employee_id,
            request_id,
            settings.APP_TODAY,
        )
        if error:
            return {"status": "error", "message": error}
        if proposal is None:
            raise RuntimeError("Leave cancellation validation returned no result.")
        _insert_pending_action(
            conn,
            session_id,
            employee_id,
            "cancel_leave",
            args,
        )
    return {
        "status": "pending_confirmation",
        "message": (
            f"Please confirm cancellation of request {proposal['request_id']} "
            f"({proposal['leave_type']} leave, {proposal['start_date']} to "
            f"{proposal['end_date']}, {proposal['working_days']} working days)."
        ),
        "data": proposal,
    }


def _execute_application(
    conn: sqlite3.Connection,
    employee_id: str,
    args: dict[str, Any],
    today: str,
) -> dict[str, Any]:
    proposal, error = _validate_application(
        conn,
        employee_id,
        args["leave_type"],
        args["start_date"],
        args["end_date"],
        today,
    )
    if error:
        return {"status": "error", "message": error}
    if proposal is None:
        raise RuntimeError("Leave application validation returned no result.")

    updated = conn.execute(
        """
        UPDATE leave_balances
        SET balance_days = balance_days - ?
        WHERE employee_id = ? AND leave_type = ? AND balance_days >= ?
        """,
        (
            proposal["working_days"],
            employee_id,
            proposal["leave_type"],
            proposal["working_days"],
        ),
    )
    if updated.rowcount != 1:
        return {
            "status": "error",
            "message": "The leave balance changed and is no longer sufficient.",
        }

    request_id = str(uuid.uuid4())
    conn.execute(
        """
        INSERT INTO leave_requests (
            request_id, employee_id, leave_type, start_date, end_date,
            working_days, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
        """,
        (
            request_id,
            employee_id,
            proposal["leave_type"],
            proposal["start_date"],
            proposal["end_date"],
            proposal["working_days"],
            datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),
        ),
    )
    return {
        "status": "success",
        "message": "Leave request submitted successfully.",
        "data": {**proposal, "request_id": request_id, "status": "pending"},
    }


def _execute_cancellation(
    conn: sqlite3.Connection,
    employee_id: str,
    args: dict[str, Any],
    today: str,
) -> dict[str, Any]:
    proposal, error = _validate_cancellation(
        conn,
        employee_id,
        args["request_id"],
        today,
    )
    if error:
        return {"status": "error", "message": error}
    if proposal is None:
        raise RuntimeError("Leave cancellation validation returned no result.")

    updated = conn.execute(
        """
        UPDATE leave_requests
        SET status = 'cancelled'
        WHERE request_id = ? AND employee_id = ?
          AND status IN ('pending', 'approved')
        """,
        (proposal["request_id"], employee_id),
    )
    if updated.rowcount != 1:
        return {
            "status": "error",
            "message": "The leave request changed and can no longer be cancelled.",
        }
    credited = conn.execute(
        """
        UPDATE leave_balances
        SET balance_days = balance_days + ?
        WHERE employee_id = ? AND leave_type = ?
        """,
        (proposal["working_days"], employee_id, proposal["leave_type"]),
    )
    if credited.rowcount != 1:
        raise RuntimeError("No balance record exists for the leave request.")
    return {
        "status": "success",
        "message": "Leave request cancelled successfully.",
        "data": proposal,
    }


def confirm_pending_leave_action(
    db_path: str,
    session_id: str,
    employee_id: str,
    today: str | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        pending = conn.execute(
            """
            SELECT tool_name, args_json
            FROM pending_leave_actions
            WHERE session_id = ? AND employee_id = ?
            """,
            (session_id, employee_id),
        ).fetchone()
        if not pending:
            return None

        tool_name = pending["tool_name"]
        args = json.loads(pending["args_json"])
        current_date = today or settings.APP_TODAY
        if tool_name == "apply_leave":
            result = _execute_application(conn, employee_id, args, current_date)
        elif tool_name == "cancel_leave":
            result = _execute_cancellation(conn, employee_id, args, current_date)
        else:
            raise ValueError(f"Unknown pending leave action: {tool_name}")
        conn.execute(
            "DELETE FROM pending_leave_actions WHERE session_id = ?",
            (session_id,),
        )
    return tool_name, args, result
