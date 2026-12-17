import json
import sqlite3
from types import SimpleNamespace

import pytest

from app.tools import leave_management
from app.tools.helper import validate_employee_access


@pytest.fixture
def employee_database():
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE employees (
            employee_id TEXT PRIMARY KEY,
            role TEXT NOT NULL,
            manager_id TEXT
        )
        """
    )
    connection.executemany(
        "INSERT INTO employees (employee_id, role, manager_id) VALUES (?, ?, ?)",
        [
            ("EMP001", "employee", None),
            ("MGR001", "manager", None),
            ("REP001", "employee", "MGR001"),
            ("EMP002", "employee", None),
            ("HR001", "hr", None),
        ],
    )
    try:
        yield connection
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("requester_id", "target_id", "expected"),
    [
        ("EMP001", "EMP001", True),
        ("EMP001", "EMP002", False),
        ("MGR001", "REP001", True),
        ("MGR001", "EMP002", False),
        ("HR001", "EMP002", True),
        ("UNKNOWN", "EMP001", False),
        ("EMP001", "UNKNOWN", False),
    ],
)
def test_leave_data_access_is_limited_by_role_and_relationship(
    employee_database,
    requester_id,
    target_id,
    expected,
):
    assert (
        validate_employee_access(employee_database, requester_id, target_id)
        is expected
    )


@pytest.mark.parametrize("target_id", [None, "me"])
def test_leave_balance_defaults_self_target_to_trusted_runtime_id(
    monkeypatch,
    tmp_path,
    target_id,
):
    database_path = str(tmp_path / "employees.db")
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE employees (
                employee_id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                manager_id TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE leave_balances (
                employee_id TEXT NOT NULL,
                leave_type TEXT NOT NULL,
                balance_days REAL NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT INTO employees VALUES (?, ?, ?)",
            ("E2001", "manager", None),
        )
        connection.execute(
            "INSERT INTO leave_balances VALUES (?, ?, ?)",
            ("E2001", "annual", 17.5),
        )
    monkeypatch.setattr(leave_management, "DB_PATH", database_path)

    result = leave_management.get_leave_balance.func(
        runtime=SimpleNamespace(state={"employee_id": "E2001"}),
        employee_id=target_id,
        leave_type="annual",
    )

    assert json.loads(result) == {
        "status": "success",
        "message": "Leave balance retrieved successfully.",
        "data": [
            {
                "employee_id": "E2001",
                "leave_type": "annual",
                "balance_days": 17.5,
            }
        ],
    }
    assert leave_management.get_leave_balance.args["employee_id"]["default"] is None
