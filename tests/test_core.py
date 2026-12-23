import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "source_code"))


@pytest.fixture(autouse=True)
def isolated_progress(tmp_path, monkeypatch):
    import progress

    monkeypatch.setattr(progress, "DATA_FILE", str(tmp_path / "progress.json"))
    yield


def quiz(subject, score, total=10):
    import progress

    progress.save_session(subject, {"score": score, "total": total, "percent": round(100 * score / total),
                                    "best_streak": 1, "weak_topics": {}, "answer_log": []})


# -- retrieval ---------------------------------------------------------------
def test_bm25_prefers_the_chunk_about_the_query():
    from retrieval import BM25, split_into_chunks

    pages = [
        "Mitosis produces two identical daughter cells. It happens in somatic cells.",
        "Meiosis produces four genetically different gametes through two divisions.",
        "The mitochondria produce ATP through cellular respiration.",
    ]
    index = BM25(split_into_chunks(pages))
    top, _ = index.search("what does meiosis produce")[0]
    assert top.page == 2


def test_bm25_returns_nothing_when_no_terms_match():
    from retrieval import BM25, split_into_chunks

    index = BM25(split_into_chunks(["Photosynthesis happens in chloroplasts."]))
    assert index.search("what is the stock market") == []


def test_chunks_stay_on_their_page_and_under_limit():
    from retrieval import split_into_chunks

    long_page = " ".join(f"Sentence {i} about osmosis." for i in range(200))
    chunks = split_into_chunks([long_page, "Short second page."], max_chars=300)
    assert all(len(c.text) <= 300 for c in chunks)
    assert chunks[-1].page == 2 and chunks[-1].text == "Short second page."


def test_spread_sample_covers_the_whole_document():
    from retrieval import Chunk, spread_sample

    chunks = [Chunk("x" * 100, page=i) for i in range(1, 101)]
    sample = spread_sample(chunks, max_chars=1000)
    assert "[page 1]" in sample and "[page 91]" in sample


# -- llm output parsing --------------------------------------------------------
def test_extract_json_from_fenced_output():
    from llm import extract_json_list

    raw = 'Here you go:\n```json\n[{"question": "q", "answer": "a"},]\n```'
    assert extract_json_list(raw) == [{"question": "q", "answer": "a"}]


def test_malformed_questions_are_dropped():
    from llm import valid_questions

    good = {"question": "q", "options": {"A": 1, "B": 2, "C": 3, "D": 4}, "answer": "B"}
    bad_answer = {**good, "answer": "E"}
    missing_option = {"question": "q", "options": {"A": 1}, "answer": "A"}
    assert valid_questions([good, bad_answer, missing_option, "junk"]) == [good]


# -- rule engine ---------------------------------------------------------------
def entry(name, task_type="general_study", intellect="average", preparedness=None, deadline=None):
    return {"subject": name, "task_type": task_type, "intellect": intellect,
            "preparedness": preparedness, "deadline_obj": deadline,
            "deadline": str(deadline) if deadline else None, "score": 0, "reasons": ""}


def test_low_quiz_average_raises_priority():
    from rule_engine import run_inference, working_memory_to_ranked

    quiz("Physics", 3)   # 30%
    quiz("Maths", 9)     # 90%
    subjects = [entry("Maths"), entry("Physics")]
    wm = run_inference(subjects)
    ranked = working_memory_to_ranked(subjects, wm)
    assert ranked[0]["subject"] == "Physics"
    assert wm.get("Physics_quiz_avg") == 30
    assert any(r["rule"] == "weak_topic" for r in wm.fired_rules)


def test_quiz_data_overrides_self_reported_weakness():
    from rule_engine import run_inference

    quiz("Chemistry", 9)  # 90%
    wm = run_inference([entry("Chemistry", intellect="weak")])
    assert wm.get("Chemistry_self_report_overridden") is True
    assert not wm.get("Chemistry_is_weak")


def test_close_deadline_beats_general_study():
    from rule_engine import run_inference, working_memory_to_ranked

    subjects = [entry("History"), entry("Biology", "exam", None, 3, date.today() + timedelta(days=1))]
    ranked = working_memory_to_ranked(subjects, run_inference(subjects))
    assert ranked[0]["subject"] == "Biology"


# -- scheduler -----------------------------------------------------------------
def minutes(hhmm):
    t = datetime.strptime(hhmm, "%H:%M")
    return t.hour * 60 + t.minute


def test_blocks_fit_inside_slots_without_overlap():
    from timetable_agent import build_time_blocks

    ranked = [{"subject": "A", "score": 30}, {"subject": "B", "score": 10}]
    slots = ["09:00-11:00", "14:00-15:30"]
    blocks = [b for b in build_time_blocks(ranked, slots) if b["type"] != "slot_header"]

    windows = [(minutes(s.split("-")[0]), minutes(s.split("-")[1])) for s in slots]
    for b in blocks:
        start, end = minutes(b["start"]), minutes(b["end"])
        assert any(ws <= start and end <= we for ws, we in windows), b
    spans = sorted((minutes(b["start"]), minutes(b["end"])) for b in blocks)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_break_after_fifty_minutes():
    from timetable_agent import build_time_blocks

    blocks = [b for b in build_time_blocks([{"subject": "A", "score": 10}], ["09:00-11:00"]) if b["type"] != "slot_header"]
    assert blocks[0]["type"] == "study" and blocks[0]["duration_mins"] == 50
    assert blocks[1]["type"] == "break"


def test_higher_priority_gets_more_time():
    from timetable_agent import allocate_time

    out = allocate_time([{"subject": "A", "score": 60}, {"subject": "B", "score": 20}], 240)
    mins = {s["subject"]: s["allocated_mins"] for s in out}
    assert mins["A"] > mins["B"] >= 20
    assert mins["A"] <= 240 * 0.6


def test_new_slot_does_not_start_with_a_break():
    from timetable_agent import build_time_blocks

    blocks = build_time_blocks([{"subject": "A", "score": 10}, {"subject": "B", "score": 10}],
                               ["09:00-09:50", "14:00-15:00"])
    after_second_header = blocks[[i for i, b in enumerate(blocks) if b["type"] == "slot_header"][1] + 1]
    assert after_second_header["type"] == "study"


# -- exam dates and planned days -------------------------------------------------
def fired(wm):
    return [r["rule"] for r in wm.fired_rules]


def test_exam_two_days_away_is_critical():
    from rule_engine import run_inference

    wm = run_inference([entry("Biology", "exam", None, 5, date.today() + timedelta(days=2))])
    assert wm.get("Biology_priority") == "CRITICAL"
    assert "exam in 2d" in wm.fired_rules[0]["reason"]


def test_studying_today_for_a_far_exam_is_not_critical():
    from progress import save_timetable
    from rule_engine import run_inference
    from timetable_agent import build_time_blocks, parse_blocks_to_tasks

    exam = entry("Biology", "exam", None, 5, date.today() + timedelta(days=13))
    tasks = parse_blocks_to_tasks(build_time_blocks([{**exam, "score": 30}], ["09:00-11:00"]))
    save_timetable(str(date.today()), tasks)
    assert "critical_exam" not in fired(run_inference([exam]))


def test_deadline_list_shows_the_exam_date_not_the_study_day():
    from progress import get_upcoming_deadlines, save_timetable
    from timetable_agent import build_time_blocks, parse_blocks_to_tasks

    exam = entry("Biology", "exam", None, 5, date.today() + timedelta(days=10))
    tasks = parse_blocks_to_tasks(build_time_blocks([{**exam, "score": 30}], ["09:00-11:00"]))
    save_timetable(str(date.today()), tasks)
    save_timetable(str(date.today() + timedelta(days=1)), tasks)
    assert [(d["subject"], d["days_away"]) for d in get_upcoming_deadlines()] == [("Biology", 10)]


def test_weekly_plan_gets_more_urgent_as_the_deadline_nears(monkeypatch):
    import timetable_agent

    monkeypatch.setattr(timetable_agent, "personalise_with_llm", lambda blocks, api_key: "")
    today, due = date.today(), date.today() + timedelta(days=6)
    config = {str(today + timedelta(days=i)): {"subject_entries": [entry("Biology", "assignment", None, 5, due)],
                                               "free_slots": ["09:00-11:00"]} for i in (0, 4)}
    blocks_by_day = timetable_agent.build_weekly_plan(config, due, "")[1]

    def reasons(offset):
        return [b["reasons"] for b in blocks_by_day[str(today + timedelta(days=offset))] if b["type"] == "study"][0]

    assert "urgent" not in reasons(0)
    assert "urgent" in reasons(4)
