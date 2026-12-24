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


# -- the public demo -----------------------------------------------------------
def open_sample_notes(page):
    at = open_page(page)
    click(at, "Use sample notes")
    return at


def test_without_a_key_the_sample_notes_show_saved_answers(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    at = open_sample_notes("Notes")
    assert any("saved example answers" in box.value for box in at.sidebar.warning)
    click(at, "Generate notes")
    assert any("port numbers" in m.value for m in at.markdown)

    at = open_sample_notes("Quiz")
    at.text_input[0].set_value("TCP")
    click(at, "New quiz")
    assert any("Question 1 of 10" in str(p.proto) for p in at.get("progress"))

    at = open_sample_notes("Flashcards")
    click(at, "Make flashcards")
    assert any("1/8" in c.value for c in at.caption)


def test_without_a_key_a_doubt_shows_the_matching_passages(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    at = open_sample_notes("Ask a doubt")
    at.text_input[0].set_value("What is fast retransmit?")
    click(at, "Answer")
    assert any("This is called fast retransmit" in m.value for m in at.markdown)


def test_without_a_key_own_notes_do_not_get_the_saved_answers(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    at = open_sample_notes("Notes")
    at.session_state["doc_name"] = "mine.txt"
    click(at, "Generate notes")
    assert "sample notes" in at.info[0].value
    assert not any("port numbers" in m.value for m in at.markdown)


def test_limit_message_is_shown_and_the_model_is_not_called(monkeypatch):
    import limits
    import llm

    calls = []
    monkeypatch.setattr(llm, "complete", lambda prompt, **kw: calls.append(prompt) or "# My notes")
    monkeypatch.setattr(limits, "LIMITS", limits.DailyLimits("test", per_visitor=1, total=9))
    at = open_sample_notes("Notes")
    click(at, "Generate notes")
    click(at, "Generate notes")
    assert len(calls) == 1
    limit_text = next(w.value for w in at.warning if "your limit of 1" in w.value)
    assert "your own key" in limit_text
    assert any("port numbers" in m.value for m in at.markdown)  # the saved example answer


def test_over_the_limit_a_doubt_shows_the_matching_passages(monkeypatch):
    import limits

    monkeypatch.setattr(limits, "LIMITS", limits.DailyLimits("test", per_visitor=0, total=9))
    at = open_sample_notes("Ask a doubt")
    at.text_input[0].set_value("What is fast retransmit?")
    click(at, "Answer")
    assert any("This is called fast retransmit" in m.value for m in at.markdown)


def test_timetable_over_the_limit_is_the_plain_schedule(monkeypatch):
    import limits
    import timetable_agent

    keys = []
    monkeypatch.setattr(timetable_agent, "personalise_with_llm", lambda blocks, api_key: keys.append(api_key) or "plan")
    monkeypatch.setattr(limits, "LIMITS", limits.DailyLimits("test", per_visitor=0, total=9))
    at = open_page("Timetable")
    at.session_state["free_slots"] = ["09:00-11:00"]
    at.session_state["subject_entries"] = [exam("Biology", 1)]
    at.run()
    click(at, "Build timetable")
    assert keys == [""]
    assert any("your limit" in w.value for w in at.warning)
    assert any("Biology" in c.label for c in at.checkbox)
