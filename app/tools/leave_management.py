import json
from typing import Literal

from langchain.tools import ToolRuntime, tool

from app.config import settings
from app.config.settings import DB_PATH
from app.database import get_connection
from app.services.leave_actions import (
    propose_leave_application,
    propose_leave_cancellation,
)
from app.tools import helper
from app.tools.schemas import CustomState

# ============================================================
# CONSTANTS
# ============================================================

ACCESS_DENIED_MESSAGE = (
    "I can't share information about that employee."
)


# ============================================================
# TOOL 1: GET LEAVE BALANCE
# ============================================================

@tool
def get_leave_balance(
    runtime: ToolRuntime[None, CustomState],
    employee_id: str | None = None,
    leave_type: Literal["annual", "sick"] | None = None
) -> str:
    """
    Get the remaining leave balance of one employee.

    Access permissions:
    - Employee: Their own balance.
    - Manager: Their own balance or a direct report's balance.
    - HR: Any one employee's balance.

    Args:
        employee_id: Optional target employee ID. Omit it to retrieve
                     the authenticated employee's own balance.
        leave_type: Optional leave type. Allowed values
                    are annual and sick. If omitted,
                    returns all leave types.

    Returns:
        JSON string containing the employee's leave balance.
    """

    # 1. Identify authenticated requester.
    requester_id = helper.get_requester_id(runtime)

    if not requester_id:
        return helper.json_error(
            "Unable to verify the requesting employee."
        )

    target_employee_id = helper.resolve_employee_target(
        requester_id,
        employee_id,
    )

    # 2. Validate target employee access.
    with get_connection(DB_PATH) as conn:

        is_authorized = helper.validate_employee_access(
            conn,
            requester_id,
            target_employee_id
        )

        if not is_authorized:
            return helper.json_error(ACCESS_DENIED_MESSAGE)

        # 3. Fetch leave balance.
        query = """
            SELECT
                employee_id,
                leave_type,
                balance_days
            FROM leave_balances
            WHERE employee_id = ?
        """

        params = [target_employee_id]

        if leave_type:
            query += " AND leave_type = ?"
            params.append(leave_type)

        query += " ORDER BY leave_type"

        rows = conn.execute(
            query,
            tuple(params)
        ).fetchall()

        data = [dict(row) for row in rows]

    if not data:
        return helper.json_success(
            [],
            "No leave balance records were found for this employee."
        )

    return helper.json_success(
        data,
        "Leave balance retrieved successfully."
    )


# ============================================================
# TOOL 2: LIST LEAVE REQUESTS
# ============================================================

@tool
def list_leave_requests(
    runtime: ToolRuntime[None, CustomState],
    employee_id: str | None = None,
    status: Literal[
        "pending",
        "approved",
        "cancelled"
    ] | None = None
) -> str:
    """
    Retrieve the leave requests of one employee.

    Access permissions:
    - Employee: Their own requests.
    - Manager: Their own requests or direct reports' requests.
    - HR: Any one employee's requests.

    Args:
        employee_id: Optional target employee ID. Omit it to retrieve
                     the authenticated employee's own requests.
        status: Optional leave request status.
                Allowed values are pending, approved
                and cancelled. If omitted, returns
                all statuses.

    Returns:
        JSON string containing the employee's leave requests.
    """

    # 1. Identify authenticated requester.
    requester_id = helper.get_requester_id(runtime)

    if not requester_id:
        return helper.json_error(
            "Unable to verify the requesting employee."
        )

    target_employee_id = helper.resolve_employee_target(
        requester_id,
        employee_id,
    )

    # 2. Validate target employee access.
    with get_connection(DB_PATH) as conn:

        is_authorized = helper.validate_employee_access(
            conn,
            requester_id,
            target_employee_id
        )

        if not is_authorized:
            return helper.json_error(ACCESS_DENIED_MESSAGE)

        # 3. Fetch leave requests.
        query = """
            SELECT
                request_id,
                employee_id,
                leave_type,
                start_date,
                end_date,
                working_days,
                created_at,
                status
            FROM leave_requests
            WHERE employee_id = ?
        """

        params = [target_employee_id]

        if status:
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY start_date DESC"

        rows = conn.execute(
            query,
            tuple(params)
        ).fetchall()

        data = [dict(row) for row in rows]

    if not data:
        return helper.json_success(
            [],
            "No matching leave requests were found."
        )

    return helper.json_success(
        data,
        "Leave requests retrieved successfully."
    )


# ============================================================
# TOOL 3: GET TEAM LEAVE
# ============================================================

@tool
def get_team_leave(
    runtime: ToolRuntime[None, CustomState],
    start_date: str,
    end_date: str
) -> str:
    """
    Get pending and approved leave requests of the
    requester's direct reports that overlap the
    requested date range.

    Managers only.

    Args:
        start_date: Beginning of the requested date range.
                    Format: YYYY-MM-DD.
        end_date: End of the requested date range.
                  Format: YYYY-MM-DD.

    Returns:
        JSON string containing matching team leave requests.
    """

    # 1. Identify authenticated requester.
    manager_id = helper.get_requester_id(runtime)

    if not manager_id:
        return helper.json_error(
            "Unable to verify the requesting employee."
        )

    # 2. Validate date range.
    try:

        start = helper.validate_iso_date(
            start_date,
            "start_date"
        )

        end = helper.validate_iso_date(
            end_date,
            "end_date"
        )

    except ValueError as exc:

        return helper.json_error(str(exc))

    if end < start:
        return helper.json_error(
            "End date must be on or after start date."
        )
    try:
        today = helper.validate_iso_date(settings.APP_TODAY, "APP_TODAY")
    except ValueError as exc:
        return helper.json_error(str(exc))
    if start.year != 2026 or end.year != 2026:
        return helper.json_error("Team leave dates must both be in 2026.")
    if start < today:
        return helper.json_error("Team leave dates must be today or later.")

    # 3. Check manager role.
    with get_connection(DB_PATH) as conn:

        requester = conn.execute(
            """
            SELECT employee_id, role
            FROM employees
            WHERE employee_id = ?
            """,
            (manager_id,)
        ).fetchone()

        if not requester or requester["role"] != "manager":
            return helper.json_error(
                "You are not authorized to use this tool."
            )

        # 4. Retrieve only direct reports' pending
        #    and approved leave overlapping the range.
        query = """
            SELECT
                lr.request_id,
                emp.employee_id,
                emp.full_name,
                lr.leave_type,
                lr.start_date,
                lr.end_date,
                lr.working_days,
                lr.created_at,
                lr.status

            FROM employees AS emp

            INNER JOIN leave_requests AS lr
                ON lr.employee_id = emp.employee_id

            WHERE
                emp.manager_id = ?

                AND lr.status IN ('pending', 'approved')

                AND lr.start_date <= ?
                AND lr.end_date >= ?

            ORDER BY lr.start_date;
        """

        rows = conn.execute(
            query,
            (
                manager_id,
                end_date,
                start_date
            )
        ).fetchall()

        data = [dict(row) for row in rows]

    if not data:
        return helper.json_success(
            [],
            "No pending or approved team leave was found "
            "for the requested date range."
        )

    return helper.json_success(
        data,
        "Team leave retrieved successfully."
    )


@tool
def apply_leave(
    runtime: ToolRuntime[None, CustomState],
    leave_type: Literal["annual", "sick"],
    start_date: str,
    end_date: str,
) -> str:
    """Propose annual or sick leave for the authenticated requester.

    Dates are inclusive YYYY-MM-DD values. The tool validates the 2026 date range,
    regional working days, balance, and overlapping requests, then waits for
    explicit confirmation before making any change.
    """
    requester_id = helper.get_requester_id(runtime)
    session_id = runtime.state.get("session_id")
    if not requester_id or not session_id:
        return helper.json_error(
            "Unable to verify the requester or conversation session."
        )

    result = propose_leave_application(
        DB_PATH,
        session_id,
        requester_id,
        leave_type,
        start_date,
        end_date,
    )
    return json.dumps(result)


@tool
def cancel_leave(
    runtime: ToolRuntime[None, CustomState],
    request_id: str,
) -> str:
    """Propose cancelling one of the authenticated requester's own requests.

    Only pending or approved requests starting after today can be cancelled.
    Explicit confirmation is required before any change is made.
    """
    requester_id = helper.get_requester_id(runtime)
    session_id = runtime.state.get("session_id")
    if not requester_id or not session_id:
        return helper.json_error(
            "Unable to verify the requester or conversation session."
        )

    result = propose_leave_cancellation(
        DB_PATH,
        session_id,
        requester_id,
        request_id,
    )
    return json.dumps(result)
