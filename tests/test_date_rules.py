from datetime import date

import pytest

from app.services.date_rules import (
    date_interpretation_context,
    next_friday,
    next_week_range,
)


@pytest.mark.parametrize(
    ("today", "expected_friday"),
    [
        (date(2026, 1, 5), date(2026, 1, 9)),
        (date(2026, 1, 9), date(2026, 1, 16)),
        (date(2026, 1, 10), date(2026, 1, 16)),
    ],
)
def test_next_friday_is_the_first_friday_after_today(today, expected_friday):
    assert next_friday(today) == expected_friday


@pytest.mark.parametrize(
    ("today", "expected_range"),
    [
        (date(2026, 1, 5), (date(2026, 1, 12), date(2026, 1, 16))),
        (date(2026, 1, 11), (date(2026, 1, 12), date(2026, 1, 16))),
        (date(2026, 12, 31), (date(2027, 1, 4), date(2027, 1, 8))),
    ],
)
def test_next_week_is_following_monday_through_friday(today, expected_range):
    assert next_week_range(today) == expected_range


def test_date_context_gives_the_model_assessment_date_interpretations():
    assert date_interpretation_context(date(2026, 1, 5)) == (
        "Current date: 2026-01-05. Dates without a year mean 2026. "
        "Next week means Monday 2026-01-12 through Friday 2026-01-16. "
        "Next Friday means 2026-01-09."
    )
