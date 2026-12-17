from datetime import date, timedelta


def next_week_range(today: date) -> tuple[date, date]:
    days_until_next_monday = 7 - today.weekday()
    monday = today + timedelta(days=days_until_next_monday)
    return monday, monday + timedelta(days=4)


def next_friday(today: date) -> date:
    days_until_friday = (4 - today.weekday()) % 7 or 7
    return today + timedelta(days=days_until_friday)


def date_interpretation_context(today: date) -> str:
    next_monday, next_friday_date = next_week_range(today)
    friday = next_friday(today)
    return (
        f"Current date: {today.isoformat()}. Dates without a year mean 2026. "
        f"Next week means Monday {next_monday.isoformat()} through Friday "
        f"{next_friday_date.isoformat()}. Next Friday means {friday.isoformat()}."
    )
