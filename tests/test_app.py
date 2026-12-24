"""Runs the real Streamlit pages without a browser. The LLM is replaced, so no key is needed."""
import sys
from datetime import date, timedelta
from pathlib import Path

import fitz
import pytest
from streamlit.testing.v1 import AppTest

SOURCE = Path(__file__).resolve().parent.parent / "source_code"
sys.path.insert(0, str(SOURCE))


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    import progress

    monkeypatch.setattr(progress, "DATA_FILE", str(tmp_path / "progress.db"))
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")


def open_page(name):
    at = AppTest.from_file(str(SOURCE / "app.py"), default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value(name).run()
    return at


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception


def exam(name, days):
    due = date.today() + timedelta(days=days)
    return {"subject": name, "task_type": "exam", "intellect": None, "preparedness": 5,
            "deadline_obj": due, "deadline": str(due), "score": 0, "reasons": ""}


def test_weekly_plan_saves_each_day_with_its_real_exam_date(monkeypatch):
    import progress
    import timetable_agent

    monkeypatch.setattr(timetable_agent, "personalise_with_llm", lambda blocks, api_key: "plan")
    at = open_page("Timetable")
    tomorrow = str(date.today() + timedelta(days=1))
    at.session_state["weekly_day_config"] = {
        tomorrow: {"subject_entries": [exam("Biology", 6)], "free_slots": ["09:00-11:00"]}}
    next(r for r in at.radio if r.label == "Plan for").set_value("Until an exam").run()
    click(at, "Build timetable")
    progress.current_user.set(at.query_params["user"])
    tasks = progress.get_timetable(tomorrow)["tasks"]
    assert {t["deadline"] for t in tasks if t["subject"] == "Biology"} == {str(date.today() + timedelta(days=6))}


def test_warning_names_the_subject_that_does_not_fit(monkeypatch):
    import timetable_agent

    monkeypatch.setattr(timetable_agent, "personalise_with_llm", lambda blocks, api_key: "plan")
    at = open_page("Timetable")
    at.session_state["free_slots"] = ["09:00-09:50"]
    at.session_state["subject_entries"] = [exam("Biology", 1), exam("Physics", 2), exam("History", 9)]
    at.run()
    click(at, "Build timetable")
    assert any("History" in w.value for w in at.warning)


def test_two_visitors_do_not_share_progress(monkeypatch):
    import timetable_agent

    monkeypatch.setattr(timetable_agent, "personalise_with_llm", lambda blocks, api_key: "plan")
    alice = open_page("Timetable")
    alice.session_state["free_slots"] = ["09:00-11:00"]
    alice.session_state["subject_entries"] = [exam("Biology", 1)]
    alice.run()
    click(alice, "Build timetable")
    alice.run()
    assert any("Biology" in c.label for c in alice.checkbox)

    bob = open_page("Timetable")
    assert not bob.checkbox


def test_opening_the_same_link_again_brings_progress_back():
    import progress

    first = open_page("Timetable")
    user = first.query_params["user"]
    progress.current_user.set(user)
    progress.save_timetable(str(date.today()), [{"subject": "Biology", "duration_mins": 50}])

    again = AppTest.from_file(str(SOURCE / "app.py"), default_timeout=30)
    again.query_params["user"] = user
    again.run()
    again.sidebar.radio[0].set_value("Timetable").run()
    assert any("Biology" in c.label for c in again.checkbox)


def test_timetable_works_without_an_api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    at = open_page("Timetable")
    at.session_state["free_slots"] = ["09:00-11:00"]
    at.session_state["subject_entries"] = [exam("Biology", 1)]
    at.run()
    click(at, "Build timetable")
    assert "| 09:00–09:50 | Biology | 50 min |" in at.session_state["last_timetable"]


def pdf(*page_texts):
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    return doc.tobytes()


def test_pdf_with_no_text_shows_an_error():
    at = open_page("Notes")
    at.sidebar.file_uploader[0].upload("scan.pdf", pdf("", ""), "application/pdf").run()
    assert any("No text found" in e.value for e in at.error)
    assert at.session_state["chunks"] is None


def test_pdf_with_some_scanned_pages_says_how_many():
    at = open_page("Notes")
    at.sidebar.file_uploader[0].upload("mixed.pdf", pdf("Osmosis moves water.", ""), "application/pdf").run()
    assert not at.error
    assert any("1 of 2 pages had no text" in c.value for c in at.caption)


def test_a_finished_task_stays_ticked(monkeypatch):
    import timetable_agent

    monkeypatch.setattr(timetable_agent, "personalise_with_llm", lambda blocks, api_key: "plan")
    at = open_page("Timetable")
    at.session_state["free_slots"] = ["09:00-09:50"]
    at.session_state["subject_entries"] = [exam("Biology", 1)]
    at.run()
    click(at, "Build timetable")
    at.run()
    old_key = at.checkbox[0].key
    at.checkbox[0].check().run()
    assert at.checkbox[0].value and at.checkbox[0].disabled
    # The browser keeps showing the old empty box unless the finished one is a new widget.
    assert at.checkbox[0].key != old_key
