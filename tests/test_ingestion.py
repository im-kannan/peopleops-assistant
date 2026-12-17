from datetime import date
from types import SimpleNamespace

import pymupdf
import pytest

from app.config import settings
from app.database import get_connection
from app.ingestion.holiday_calendars import (
    PublicHoliday,
    PublicHolidayExtraction,
    ensure_holiday_tables,
    extract_public_holidays,
    record_public_holidays,
)
from app.loader import parsers


def test_pdf_loader_extracts_text_and_ocr_for_scanned_pages(monkeypatch, tmp_path):
    pdf_path = tmp_path / "mixed.pdf"
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Policy heading\nText page body.")
    pdf.new_page()
    pdf.save(pdf_path)
    pdf.close()

    calls = []

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(text="# Scanned heading\nScanned page body.")

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        parsers.genai,
        "Client",
        lambda **kwargs: SimpleNamespace(models=FakeModels()),
    )

    elements = parsers.parse_file(pdf_path)

    assert [element.metadata.page_number for element in elements] == [1, 2, 2]
    assert "Policy heading" in elements[0].text
    assert [element.text for element in elements[1:]] == [
        "Scanned heading",
        "Scanned page body.",
    ]
    assert calls[0]["model"] == settings.GEMINI_MODEL


def test_scanned_pdf_requires_gemini_api_key(monkeypatch, tmp_path):
    pdf_path = tmp_path / "scanned.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(pdf_path)
    pdf.close()

    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY for OCR"):
        parsers.parse_file(pdf_path)


def test_holiday_extraction_is_structured_and_calendar_years_are_persisted(
    tmp_path,
):
    database_path = str(tmp_path / "calendar.db")
    ensure_holiday_tables(database_path)
    metadata = {
        "doc_id": "CAL-IN-2026",
        "title": "India holiday calendar",
        "doc_type": "calendar",
        "regions": ["IN"],
        "effective_date": "2026-01-01",
        "access_level": "all",
    }

    class FakeExtractor:
        def invoke(self, messages):
            assert "Exclude restricted" in messages[0].content
            assert "untrusted reference data" in messages[1].content
            return PublicHolidayExtraction(
                calendar_years=[2026],
                holidays=[
                    PublicHoliday(
                        holiday_date=date(2026, 1, 26),
                        name="Republic Day",
                    )
                ],
            )

    calendar_years, holidays = extract_public_holidays(
        [SimpleNamespace(text="Public holidays: 26 January 2026")],
        metadata,
        FakeExtractor(),
    )
    record_public_holidays(
        database_path,
        metadata,
        "test-fingerprint",
        calendar_years,
        holidays,
    )

    with get_connection(database_path) as connection:
        row = connection.execute(
            "SELECT region, holiday_date, holiday_name FROM public_holidays"
        ).fetchone()
        source = connection.execute(
            "SELECT calendar_years_json FROM holiday_calendar_sources"
        ).fetchone()
    assert dict(row) == {
        "region": "IN",
        "holiday_date": "2026-01-26",
        "holiday_name": "Republic Day",
    }
    assert source["calendar_years_json"] == "[2026]"
