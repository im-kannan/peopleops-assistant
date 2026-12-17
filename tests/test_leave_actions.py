import sqlite3
from datetime import date

import pytest

from app.config import settings
from app.database import get_connection
from app.ingestion.holiday_calendars import (
    PublicHoliday,
    ensure_holiday_tables,
    record_public_holidays,
)
from app.services.leave_actions import (
    calculate_working_days,
    confirm_pending_leave_action,
    ensure_pending_leave_actions_table,
    propose_leave_application,
    propose_leave_cancellation,
)


@pytest.fixture
def leave_database(tmp_path, monkeypatch):
    database_path = str(tmp_path / "leave.db")
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE employees (
                employee_id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                region TEXT NOT NULL
            );
            CREATE TABLE leave_balances (
                employee_id TEXT NOT NULL,
                leave_type TEXT NOT NULL,
                balance_days REAL NOT NULL,
                PRIMARY KEY (employee_id, leave_type)
            );
            CREATE TABLE leave_requests (
                request_id TEXT PRIMARY KEY,
                employee_id TEXT NOT NULL,
                leave_type TEXT NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                working_days INTEGER NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO employees VALUES ('EMP001', 'employee', 'IN');
            INSERT INTO employees VALUES ('EMP002', 'employee', 'IN');
            INSERT INTO leave_balances VALUES ('EMP001', 'annual', 10);
            INSERT INTO leave_balances VALUES ('EMP001', 'sick', 5);
            INSERT INTO leave_balances VALUES ('EMP002', 'annual', 10);
            INSERT INTO leave_balances VALUES ('EMP002', 'sick', 5);
            """
        )
    ensure_holiday_tables(database_path)
    ensure_pending_leave_actions_table(database_path)
    record_public_holidays(
        database_path,
        {
            "doc_id": "CAL-GLOBAL-2026",
            "title": "Global calendar",
            "doc_type": "calendar",
            "regions": ["GLOBAL"],
            "effective_date": "2026-01-01",
            "access_level": "all",
        },
        "global-fingerprint",
        [2026],
        [PublicHoliday(holiday_date=date(2026, 1, 2), name="Global Day")],
    )
    record_public_holidays(
        database_path,
        {
            "doc_id": "CAL-IN-2026",
            "title": "India calendar",
            "doc_type": "calendar",
            "regions": ["IN"],
            "effective_date": "2026-01-01",
            "access_level": "all",
        },
        "india-fingerprint",
        [2026],
        [PublicHoliday(holiday_date=date(2026, 1, 5), name="Regional Day")],
    )
    monkeypatch.setattr(settings, "APP_TODAY", "2026-01-01")
    return database_path


def test_working_days_exclude_weekends_and_use_region_over_global(leave_database):
    with get_connection(leave_database) as connection:
        working_days = calculate_working_days(
            connection,
            "IN",
            "employee",
            date(2026, 1, 2),
            date(2026, 1, 6),
        )

    assert working_days == 2


def test_weekend_only_range_has_zero_working_days(leave_database):
    with get_connection(leave_database) as connection:
        working_days = calculate_working_days(
            connection,
            "IN",
            "employee",
            date(2026, 1, 3),
            date(2026, 1, 4),
        )

    assert working_days == 0


def test_equal_precedence_calendar_conflict_is_not_silently_resolved(
    leave_database,
):
    record_public_holidays(
        leave_database,
        {
            "doc_id": "CAL-IN-2026-CONFLICT",
            "title": "Conflicting India calendar",
            "doc_type": "calendar",
            "regions": ["IN"],
            "effective_date": "2026-01-01",
            "access_level": "all",
        },
        "conflict-fingerprint",
        [2026],
        [PublicHoliday(holiday_date=date(2026, 1, 2), name="Other Day")],
    )

    with (
        get_connection(leave_database) as connection,
        pytest.raises(ValueError, match="calendars conflict"),
    ):
        calculate_working_days(
            connection,
            "IN",
            "employee",
            date(2026, 1, 2),
            date(2026, 1, 2),
        )


def test_leave_application_waits_for_confirmation_then_updates_atomically(
    leave_database,
):
    proposal = propose_leave_application(
        leave_database,
        "session-1",
        "EMP001",
        "annual",
        "2026-01-02",
        "2026-01-06",
    )
    assert proposal["status"] == "pending_confirmation"

    with get_connection(leave_database) as connection:
        assert connection.execute(
            "SELECT balance_days FROM leave_balances WHERE employee_id='EMP001' "
            "AND leave_type='annual'"
        ).fetchone()["balance_days"] == 10
        assert connection.execute("SELECT COUNT(*) AS count FROM leave_requests").fetchone()[
            "count"
        ] == 0

    confirmed = confirm_pending_leave_action(
        leave_database,
        "session-1",
        "EMP001",
    )
    assert confirmed is not None
    tool_name, args, result = confirmed
    assert tool_name == "apply_leave"
    assert args == {
        "leave_type": "annual",
        "start_date": "2026-01-02",
        "end_date": "2026-01-06",
    }
    assert result["status"] == "success"
    assert result["data"]["working_days"] == 2

    with get_connection(leave_database) as connection:
        balance = connection.execute(
            "SELECT balance_days FROM leave_balances WHERE employee_id='EMP001' "
            "AND leave_type='annual'"
        ).fetchone()["balance_days"]
        request = connection.execute(
            "SELECT * FROM leave_requests WHERE employee_id='EMP001'"
        ).fetchone()
    assert balance == 8
    assert request["status"] == "pending"
    assert request["working_days"] == 2
    assert len(request["request_id"]) == 36
    assert confirm_pending_leave_action(leave_database, "session-1", "EMP001") is None


@pytest.mark.parametrize(
    ("leave_type", "start_date", "end_date", "reason"),
    [
        ("annual", "2026-01-03", "2026-01-04", "no working days"),
        ("annual", "2025-12-31", "2026-01-02", "both be in 2026"),
        ("annual", "2025-12-30", "2025-12-31", "both be in 2026"),
        ("annual", "2026-01-06", "2026-01-02", "on or after the start date"),
        ("annual", "not-a-date", "2026-01-06", "YYYY-MM-DD"),
        ("other", "2026-01-02", "2026-01-06", "annual or sick"),
    ],
)
def test_leave_application_rejects_invalid_requests(
    leave_database,
    leave_type,
    start_date,
    end_date,
    reason,
):
    result = propose_leave_application(
        leave_database,
        "session-invalid",
        "EMP001",
        leave_type,
        start_date,
        end_date,
    )

    assert result["status"] == "error"
    assert reason in result["message"]


def test_leave_application_rejects_insufficient_balance_and_overlapping_dates(
    leave_database,
):
    with get_connection(leave_database) as connection:
        connection.execute(
            "UPDATE leave_balances SET balance_days = 1 "
            "WHERE employee_id='EMP001' AND leave_type='annual'"
        )
    insufficient = propose_leave_application(
        leave_database,
        "session-insufficient",
        "EMP001",
        "annual",
        "2026-01-02",
        "2026-01-06",
    )
    assert insufficient["status"] == "error"
    assert "current annual balance is 1 days" in insufficient["message"]

    with get_connection(leave_database) as connection:
        connection.execute(
            "UPDATE leave_balances SET balance_days = 10 "
            "WHERE employee_id='EMP001' AND leave_type='annual'"
        )
        connection.execute(
            """
            INSERT INTO leave_requests VALUES
            ('EXISTING', 'EMP001', 'annual', '2026-01-05', '2026-01-05',
             1, 'approved', '2026-01-01T00:00:00+00:00')
            """
        )
    overlap = propose_leave_application(
        leave_database,
        "session-overlap",
        "EMP001",
        "annual",
        "2026-01-02",
        "2026-01-06",
    )
    assert overlap["status"] == "error"
    assert "overlap an existing" in overlap["message"]


def test_cancellation_requires_confirmation_and_restores_balance_once(
    leave_database,
):
    with get_connection(leave_database) as connection:
        connection.execute(
            "UPDATE leave_balances SET balance_days = 8 "
            "WHERE employee_id='EMP001' AND leave_type='annual'"
        )
        connection.execute(
            """
            INSERT INTO leave_requests VALUES
            ('REQUEST-1', 'EMP001', 'annual', '2026-01-06', '2026-01-07',
             2, 'approved', '2026-01-01T00:00:00+00:00')
            """
        )

    proposal = propose_leave_cancellation(
        leave_database,
        "cancel-session",
        "EMP001",
        "REQUEST-1",
    )
    assert proposal["status"] == "pending_confirmation"
    with get_connection(leave_database) as connection:
        assert connection.execute(
            "SELECT balance_days FROM leave_balances WHERE employee_id='EMP001' "
            "AND leave_type='annual'"
        ).fetchone()["balance_days"] == 8

    confirmed = confirm_pending_leave_action(
        leave_database,
        "cancel-session",
        "EMP001",
    )
    assert confirmed is not None
    assert confirmed[2]["status"] == "success"
    with get_connection(leave_database) as connection:
        assert connection.execute(
            "SELECT status FROM leave_requests WHERE request_id='REQUEST-1'"
        ).fetchone()["status"] == "cancelled"
        assert connection.execute(
            "SELECT balance_days FROM leave_balances WHERE employee_id='EMP001' "
            "AND leave_type='annual'"
        ).fetchone()["balance_days"] == 10


def test_cancellation_cannot_target_another_employees_request(leave_database):
    with get_connection(leave_database) as connection:
        connection.execute(
            """
            INSERT INTO leave_requests VALUES
            ('PRIVATE-REQUEST', 'EMP001', 'annual', '2026-01-06', '2026-01-07',
             2, 'approved', '2026-01-01T00:00:00+00:00')
            """
        )

    result = propose_leave_cancellation(
        leave_database,
        "foreign-cancel-session",
        "EMP002",
        "PRIVATE-REQUEST",
    )

    assert result["status"] == "error"
    assert "No leave request was found" in result["message"]
    with get_connection(leave_database) as connection:
        request = connection.execute(
            "SELECT status FROM leave_requests WHERE request_id='PRIVATE-REQUEST'"
        ).fetchone()
        balance = connection.execute(
            "SELECT balance_days FROM leave_balances "
            "WHERE employee_id='EMP002' AND leave_type='annual'"
        ).fetchone()["balance_days"]
        pending_count = connection.execute(
            "SELECT COUNT(*) AS count FROM pending_leave_actions"
        ).fetchone()["count"]
    assert request["status"] == "approved"
    assert balance == 10
    assert pending_count == 0


def test_cancellation_rejects_requests_starting_today_or_already_cancelled(
    leave_database,
):
    with get_connection(leave_database) as connection:
        connection.executemany(
            """
            INSERT INTO leave_requests VALUES
            (?, 'EMP001', 'annual', ?, ?, 1, ?, '2026-01-01T00:00:00+00:00')
            """,
            [
                ("TODAY", "2026-01-01", "2026-01-01", "pending"),
                ("CANCELLED", "2026-01-06", "2026-01-06", "cancelled"),
            ],
        )
    today = propose_leave_cancellation(
        leave_database,
        "session-today",
        "EMP001",
        "TODAY",
    )
    cancelled = propose_leave_cancellation(
        leave_database,
        "session-cancelled",
        "EMP001",
        "CANCELLED",
    )

    assert today["status"] == "error"
    assert "starting after today" in today["message"]
    assert cancelled["status"] == "error"
    assert "pending or approved" in cancelled["message"]
