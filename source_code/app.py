"""AI Study Assistant: study assistant over your own notes.

Run with: streamlit run source_code/app.py
"""
import json
import os
import secrets
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
load_dotenv()

import limits  # noqa: E402
import llm  # noqa: E402
from own_key import own_keys  # noqa: E402
from progress import (  # noqa: E402
    _load, current_user, get_agent_recommendation, get_all_subjects, get_completion_rate, get_missed_tasks,
    get_overall_average, get_scores_by_subject, get_streak, get_subject_history, get_timetable,
    get_total_sessions, get_upcoming_deadlines, get_weak_topics, mark_task_complete,
    reschedule_task, save_session, save_timetable, suggest_reschedule_slots,
)
from prompts import DOUBT_PROMPT, FLASHCARD_PROMPT, NOTE_MAKER_PROMPT, QUIZ_PROMPT  # noqa: E402
from quiz_engine import QuizEngine  # noqa: E402
from retrieval import BM25, format_context, load_pages, spread_sample, split_into_chunks  # noqa: E402
from timetable_agent import (  # noqa: E402
    build_weekly_plan, generate_timetable, parse_blocks_to_tasks,
)

st.set_page_config(page_title="AI Study Assistant", layout="wide")

# There is no login. A random id in the page link says whose progress this is.
if not st.query_params.get("user"):
    st.query_params["user"] = secrets.token_urlsafe(16)
current_user.set(st.query_params["user"])

css_path = os.path.join(os.path.dirname(__file__), "..", "style.css")
if os.path.exists(css_path):
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
SAMPLE_NOTES = "transport_layer_notes.txt"
WITHOUT_MODEL = ("Until then, no language model is used: the sample notes show saved example answers, \"Ask a doubt\" "
                 "shows the best-matching passages, and Timetable and Progress still work.")
CHART_COLORS = ["#2f5d50", "#c0843d", "#5b7fa6", "#9a4f5c", "#7a8b3a", "#6b6b6b"]

defaults = {
    "engine": QuizEngine(),
    "quiz_subject": "",
    "quiz_saved": False,
    "last_result": None,
    "notes_output": "",
    "flashcards": [],
    "fc_index": 0,
    "fc_flipped": False,
    "doc_name": None,
    "upload_id": None,
    "chunks": None,
    "page_count": 0,
    "blank_pages": 0,
    "index": None,
    "answer": None,
    "answer_pages": [],
    "subject_entries": [],
    "free_slots": [],
    "last_timetable": None,
    "fired_rules": [],
    "left_out": [],
    "weekly_day_config": {},
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)


def over_limit(calls: int = 1) -> bool:
    """Counts model calls on this app's key. Shows a message and returns True if none are left."""
    if own_key:
        return False
    message = limits.LIMITS.take(limits.visitor_id(st.context.headers), cost=calls)
    st.session_state.limit_message = message
    if message:
        st.warning(f"{message} {WITHOUT_MODEL}")
    return bool(message)


def saved_answer(kind: str) -> str | None:
    """Without the model: an answer it gave earlier for the sample notes."""
    if st.session_state.doc_name != SAMPLE_NOTES:
        st.info("Without the language model, this page only has examples for the sample notes. Click "
                "\"Use sample notes\" in the sidebar, or add your own key there.")
        return None
    answer = json.loads((SAMPLES / "saved_answers.json").read_text(encoding="utf-8"))[kind]
    return answer if isinstance(answer, str) else json.dumps(answer)


def ask_llm(prompt: str, kind: str) -> str | None:
    if not api_key:
        return saved_answer(kind)
    answer = None if over_limit() else call_llm(prompt)
    return answer if answer or own_key else saved_answer(kind)


def call_llm(prompt: str) -> str | None:
    try:
        return llm.complete(prompt, api_key=api_key)
    except Exception as exc:  # noqa: BLE001 - show the error instead of crashing the page
        st.error(f"LLM call failed: {exc}")
        if not own_key:
            st.session_state.limit_message = "The language model can't be reached."
        return None


def open_document(name: str, data: bytes) -> None:
    with st.spinner("Reading..."):
        pages = load_pages(name, data)
        chunks = split_into_chunks(pages)
    if not chunks:
        st.error(f"No text found in {name}. If it is a scan, run it through an OCR tool first.")
        return
    st.session_state.update(
        doc_name=name, chunks=chunks, index=BM25(chunks),
        page_count=len(pages), blank_pages=sum(not p.strip() for p in pages),
        notes_output="", answer=None, flashcards=[],
    )


def require_document() -> None:
    if st.session_state.chunks is None:
        st.info("Upload your notes (PDF or .txt) in the sidebar first, or click \"Use sample notes\".")
        st.stop()


# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### AI Study Assistant")
    uploaded = st.file_uploader("Your notes", type=["pdf", "txt"])
    if st.button("Use sample notes", width="stretch"):
        open_document(SAMPLE_NOTES, (SAMPLES / SAMPLE_NOTES).read_bytes())
    elif uploaded and uploaded.file_id != st.session_state.upload_id:
        # Only a new upload counts, so an older one does not replace the sample on the next click.
        st.session_state.upload_id = uploaded.file_id
        open_document(uploaded.name, uploaded.getvalue())
    st.caption("Files stay in memory and are not saved. Their text is sent to Groq to write the answers.")
    if st.session_state.chunks:
        st.caption(f"{st.session_state.doc_name} · {len(st.session_state.chunks)} chunks")
        if st.session_state.blank_pages:
            st.caption(f"{st.session_state.blank_pages} of {st.session_state.page_count} pages had no text "
                       "(scanned or blank) and were skipped.")

    page = st.radio("Go to", ["Notes", "Ask a doubt", "Quiz", "Flashcards", "Progress", "Timetable"],
                    label_visibility="collapsed")
    own_key = own_keys({"Groq": "https://console.groq.com/keys"})["Groq"]
    api_key = own_key or llm.get_api_key()
    if own_key:
        st.session_state.pop("limit_message", None)
    if not api_key:
        st.warning("Demo mode: there is no API key, so no language model is called. The sample notes come with "
                   "saved example answers.")
    elif st.session_state.get("limit_message"):
        st.warning("No language model right now, so answers for the sample notes are saved examples. "
                   "Add your own key above to use the real one.")
    st.caption("No login: your progress belongs to this page's link. Bookmark it to come back, "
               "and don't share it. On a free server, progress is lost when the server restarts.")


# ── notes ─────────────────────────────────────────────────────────────────────
if page == "Notes":
    st.header("Revision notes")
    require_document()
    st.caption("Generated from the whole document, sampled evenly so later chapters aren't dropped.")
    if st.button("Generate notes", type="primary"):
        with st.spinner("Writing notes..."):
            out = ask_llm(NOTE_MAKER_PROMPT.format(context=spread_sample(st.session_state.chunks, 15000)), "notes")
            if out:
                st.session_state.notes_output = out
    if st.session_state.notes_output:
        st.markdown(st.session_state.notes_output)
        st.download_button("Download as markdown", st.session_state.notes_output, file_name="notes.md")


# ── doubt ─────────────────────────────────────────────────────────────────────
elif page == "Ask a doubt":
    st.header("Ask a doubt")
    require_document()
    question = st.text_input("Question", placeholder="e.g. What's the difference between TCP and UDP?")
    if st.button("Answer", type="primary") and question.strip():
        hits = st.session_state.index.search(question, top_k=4)
        if not hits:
            st.session_state.answer = "None of your notes mention those terms."
            st.session_state.answer_pages = []
        else:
            with st.spinner("Searching your notes..."):
                st.session_state.answer = None
                if api_key and not over_limit():
                    prompt = DOUBT_PROMPT.format(context=format_context(hits), question=question)
                    st.session_state.answer = call_llm(prompt)
                if st.session_state.answer is None and not own_key:
                    st.session_state.answer = "The passages in your notes that match best:\n\n" + format_context(hits)
                st.session_state.answer_pages = sorted({c.page for c, _ in hits})
    if st.session_state.answer:
        st.markdown(st.session_state.answer)
        if st.session_state.answer_pages:
            st.caption("Looked at pages " + ", ".join(map(str, st.session_state.answer_pages)))


# ── quiz ──────────────────────────────────────────────────────────────────────
elif page == "Quiz":
    st.header("Quiz")
    require_document()
    engine: QuizEngine = st.session_state.engine

    col1, col2 = st.columns([4, 1])
    subject = col1.text_input("Topic", placeholder="e.g. Cell division", label_visibility="collapsed")
    if col2.button("New quiz", type="primary", width="stretch") and subject.strip():
        hits = st.session_state.index.search(subject, top_k=6)
        context = format_context(hits) if hits else spread_sample(st.session_state.chunks)
        with st.spinner("Writing questions..."):
            raw = ask_llm(QUIZ_PROMPT.format(context=context), "quiz")
        if raw:
            try:
                questions = llm.valid_questions(llm.extract_json_list(raw))
            except ValueError:
                questions = []
            if questions:
                engine.load_questions(questions)
                st.session_state.update(quiz_subject=subject.strip(), last_result=None, quiz_saved=False)
                st.rerun()
            else:
                st.error("The model returned no usable questions. Try again.")

    if not engine.is_loaded():
        st.caption("Pick a topic from your notes. Wrong answers are saved as weak topics and feed the timetable.")
        st.stop()

    if engine.is_finished():
        summary = engine.get_summary()
        if not st.session_state.quiz_saved:  # only once, not on every rerun
            save_session(st.session_state.quiz_subject, summary)
            st.session_state.quiz_saved = True

        st.subheader(f"{st.session_state.quiz_subject}: {summary['score']}/{summary['total']}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Score", f"{summary['percent']}%")
        m2.metric("Best streak", summary["best_streak"])
        m3.metric("Weak topics", len(engine.get_weak_topics()))
        st.write(engine.get_performance_label())
        for topic, count in engine.get_weak_topics():
            st.markdown(f"- **{topic}**: {count} wrong")
        with st.expander("Review answers"):
            for i, log in enumerate(summary["answer_log"], 1):
                mark = "✓" if log["was_correct"] else "✗"
                st.markdown(f"{mark} **Q{i}.** {log['question']}")
                if not log["was_correct"]:
                    st.caption(f"You: {log['user_answer']} · Correct: {log['correct_answer']}")
        if st.button("Clear quiz"):
            engine.load_questions([])
            st.rerun()
        st.stop()

    q, num, total = engine.get_current_question(), engine.get_question_number(), engine.get_total_questions()
    st.progress((num - 1) / total, text=f"Question {num} of {total} · score {engine.score}")

    if st.session_state.last_result:
        result, correct, explanation = st.session_state.last_result
        (st.success if result == "correct" else st.error)(
            "Correct." if result == "correct" else f"Not quite. The answer was {correct}."
        )
        if explanation:
            st.caption(explanation)
        st.session_state.last_result = None

    with st.container(border=True):
        st.caption(q["topic"])
        st.markdown(f"**{q['question']}**")
        choice = st.radio("Answer", list(q["options"]), key=f"q{num}", label_visibility="collapsed",
                          format_func=lambda k: f"{k}. {q['options'][k]}")
    if st.button("Submit", type="primary"):
        st.session_state.last_result = engine.submit_answer(choice)
        st.rerun()


# ── flashcards ────────────────────────────────────────────────────────────────
elif page == "Flashcards":
    st.header("Flashcards")
    require_document()
    if st.button("Make flashcards", type="primary"):
        with st.spinner("Picking key concepts..."):
            raw = ask_llm(FLASHCARD_PROMPT.format(context=spread_sample(st.session_state.chunks)), "flashcards")
        if raw:
            try:
                cards = llm.valid_flashcards(llm.extract_json_list(raw))
            except ValueError:
                cards = []
            if cards:
                st.session_state.update(flashcards=cards, fc_index=0, fc_flipped=False)
            else:
                st.error("Couldn't read the flashcards from the model. Try again.")

    cards = st.session_state.flashcards
    if cards:
        idx = st.session_state.fc_index
        card = cards[idx]
        flipped = st.session_state.fc_flipped
        with st.container(border=True):
            st.caption(f"{'Answer' if flipped else 'Question'} · {idx + 1}/{len(cards)}")
            st.markdown(f"<div class='card-body'>{card['answer'] if flipped else card['question']}</div>",
                        unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        if c1.button("Previous", width="stretch", disabled=idx == 0):
            st.session_state.update(fc_index=idx - 1, fc_flipped=False)
            st.rerun()
        if c2.button("Flip", width="stretch"):
            st.session_state.fc_flipped = not flipped
            st.rerun()
        if c3.button("Next", width="stretch", disabled=idx == len(cards) - 1):
            st.session_state.update(fc_index=idx + 1, fc_flipped=False)
            st.rerun()


# ── progress ──────────────────────────────────────────────────────────────────
elif page == "Progress":
    st.header("Progress")
    if get_total_sessions() == 0 and not _load().get("timetables"):
        st.info("Nothing yet. Take a quiz or make a timetable and it'll show up here.")
        st.stop()

    completion = get_completion_rate(days=7)
    avg_completion = sum(d["rate"] for d in completion) / max(len(completion), 1)
    weak = get_weak_topics(top_n=10)
    c = st.columns(5)
    c[0].metric("Quizzes", get_total_sessions())
    c[1].metric("Average", f"{get_overall_average()}%")
    c[2].metric("Weak topics", len(weak))
    c[3].metric("Day streak", get_streak())
    c[4].metric("Tasks done (7d)", f"{avg_completion:.0f}%")

    st.info(get_agent_recommendation())
    left, right = st.columns([3, 2])

    with left:
        rows = [
            {"Date": s["date"], "Subject": subj, "Score (%)": s["percent"]}
            for subj in get_all_subjects() for s in get_subject_history(subj)
        ]
        if rows:
            st.subheader("Quiz scores")
            fig = px.line(pd.DataFrame(rows), x="Date", y="Score (%)", color="Subject", markers=True,
                          color_discrete_sequence=CHART_COLORS)
            fig.add_hline(y=60, line_dash="dot", line_color="#9a4f5c", annotation_text="weak below 60%")
            fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")

        st.subheader("Tasks, last 7 days")
        cdf = pd.DataFrame(completion).set_index("date")[["completed", "missed"]]
        st.bar_chart(cdf, color=["#2f5d50", "#d9b3a3"], height=220)

    with right:
        st.subheader("Weak topics")
        if weak:
            st.dataframe(pd.DataFrame(weak, columns=["topic", "times wrong"]), hide_index=True,
                         width="stretch")
        else:
            st.caption("None so far.")

        by_subject = get_scores_by_subject()
        if by_subject:
            st.subheader("Average by subject")
            st.bar_chart(pd.Series(by_subject, name="avg %"), color="#2f5d50", height=200)

        st.subheader("Deadlines")
        deadlines = get_upcoming_deadlines()
        for d in deadlines:
            st.markdown(f"- **{d['subject']}** {d['type']}: {d['date']} ({d['days_away']} days)")
        if not deadlines:
            st.caption("No upcoming deadlines.")


# ── timetable ─────────────────────────────────────────────────────────────────
elif page == "Timetable":
    st.header("Timetable")
    st.caption("Rule engine ranks subjects → scheduler fits them into your free slots → an LLM suggests what to do in each block.")

    def slot_editor(slots: list, key: str) -> None:
        a, b, c = st.columns([2, 2, 1])
        start = a.time_input("From", datetime.strptime("09:00", "%H:%M").time(), key=f"from_{key}")
        end = b.time_input("To", datetime.strptime("11:00", "%H:%M").time(), key=f"to_{key}")
        c.write("")
        if c.button("Add", key=f"addslot_{key}"):
            if end <= start:
                st.warning("End time must be after start time.")
            else:
                label = f"{start.strftime('%H:%M')}-{end.strftime('%H:%M')}"
                if label not in slots:
                    slots.append(label)
                    st.rerun()
        for i, slot in enumerate(slots):
            s1, s2 = st.columns([5, 1])
            s1.write(slot)
            if s2.button("×", key=f"rmslot_{key}_{i}"):
                slots.pop(i)
                st.rerun()

    def subject_editor(entries: list, key: str, day: date, due: date) -> None:
        name = st.text_input("Subject", key=f"name_{key}", placeholder="e.g. Physics")
        kind = st.selectbox("Type", ["General Study", "Assignment", "Exam"], key=f"kind_{key}")
        level = prep = deadline = None
        if kind == "General Study":
            level = st.select_slider("Your level", ["Weak", "Average", "Strong"], "Average", key=f"lvl_{key}").lower()
        else:
            prep = st.slider("How prepared are you? (1-10)", 1, 10, 5, key=f"prep_{key}")
            deadline = st.date_input("Due", due, min_value=day, key=f"due_{key}")
        if st.button("Add subject", key=f"addsub_{key}") and name.strip():
            entries.append({
                "subject": name.strip(),
                "task_type": kind.lower().replace(" ", "_"),
                "intellect": level,
                "preparedness": prep,
                "deadline_obj": deadline,
                "deadline": str(deadline) if deadline else None,
                "score": 0,
                "reasons": "",
            })
            st.rerun()
        for i, e in enumerate(entries):
            s1, s2 = st.columns([5, 1])
            s1.write(f"**{e['subject']}** · {e['task_type'].replace('_', ' ')}")
            if s2.button("×", key=f"rmsub_{key}_{i}"):
                entries.pop(i)
                st.rerun()

    plan_tab, today_tab, missed_tab = st.tabs(["Plan", "Today", "Missed"])

    with plan_tab:
        form, result = st.columns([2, 3])
        with form:
            mode = st.radio("Plan for", ["One day", "Until an exam"], horizontal=True)
            if mode == "One day":
                st.markdown("**Free time**")
                slot_editor(st.session_state.free_slots, "day")
                st.markdown("**Subjects**")
                subject_editor(st.session_state.subject_entries, "day", date.today(), date.today() + timedelta(days=3))
                ready = bool(st.session_state.free_slots and st.session_state.subject_entries)
            else:
                exam_date = st.date_input("Exam date", date.today() + timedelta(days=7),
                                          min_value=date.today() + timedelta(days=1))
                cfg_all = st.session_state.weekly_day_config
                for i in range(max((exam_date - date.today()).days, 1)):
                    day = date.today() + timedelta(days=i)
                    cfg = cfg_all.setdefault(str(day), {"subject_entries": [], "free_slots": []})
                    with st.expander(day.strftime("%A %d %b"), expanded=i == 0):
                        slot_editor(cfg["free_slots"], str(day))
                        subject_editor(cfg["subject_entries"], str(day), day, exam_date)
                ready = any(c["free_slots"] and c["subject_entries"] for c in cfg_all.values())

            if st.button("Build timetable", type="primary", width="stretch",
                         disabled=not ready):
                # One model call per planned day. Over the limit, the schedule comes without suggestions.
                calls = 1 if mode == "One day" else sum(
                    bool(c["free_slots"] and c["subject_entries"]) for c in cfg_all.values())
                key = "" if not api_key or over_limit(calls) else api_key
                with st.spinner("Ranking subjects and scheduling..."):
                    if mode == "One day":
                        markdown, blocks, fired_rules, left_out = generate_timetable(
                            st.session_state.subject_entries, st.session_state.free_slots, key)
                        save_timetable(str(date.today()), parse_blocks_to_tasks(blocks), "daily")
                    else:
                        markdown, blocks_by_day, fired_rules, left_out = build_weekly_plan(
                            st.session_state.weekly_day_config, exam_date, key)
                        for day_str, blocks in blocks_by_day.items():
                            if not get_timetable(day_str).get("tasks"):
                                save_timetable(day_str, parse_blocks_to_tasks(blocks), "weekly")
                st.session_state.last_timetable = markdown
                st.session_state.fired_rules = fired_rules
                st.session_state.left_out = left_out

        with result:
            if st.session_state.left_out:
                st.warning("Not enough free time for: " + ", ".join(st.session_state.left_out)
                           + ". Add free time or remove a subject.")
            if st.session_state.last_timetable:
                st.markdown(st.session_state.last_timetable)
                if st.session_state.fired_rules:
                    with st.expander("Why this order (rules that fired)"):
                        for r in st.session_state.fired_rules:
                            st.markdown(f"- `{r['rule']}`: {r['reason']}")
            else:
                st.caption("Add free time and subjects, then build.")

    with today_tab:
        today = str(date.today())
        tasks = get_timetable(today).get("tasks", [])
        st.markdown(f"**{date.today().strftime('%A, %d %B')}**")
        if not tasks:
            st.caption("No plan for today yet.")
        else:
            done = sum(t.get("completed", False) for t in tasks)
            st.progress(done / len(tasks), text=f"{done} of {len(tasks)} done")
            for t in tasks:
                label = f"{t.get('start_time', '')}  {t['subject']} · {t.get('duration_mins', '?')} min"
                if st.checkbox(label, value=t.get("completed", False), key=f"chk_{t['id']}_{t.get('completed', False)}",
                               disabled=t.get("completed", False)):
                    if not t.get("completed"):
                        mark_task_complete(today, t["id"])
                        st.rerun()

    with missed_tab:
        day = st.date_input("Day", date.today() - timedelta(days=1), max_value=date.today())
        missed = get_missed_tasks(str(day))
        if not missed:
            st.caption(f"Nothing missed on {day.strftime('%d %b')}.")
        for t in missed:
            with st.expander(f"{t['subject']} · {t.get('duration_mins', '?')} min"):
                options = suggest_reschedule_slots(t)
                if not options:
                    st.caption("No free day in the next week.")
                for rank, slot in enumerate(options, 1):
                    a, b = st.columns([4, 1])
                    a.write(f"{rank}. {slot['day_name']}: {slot['free_mins']} min free")
                    if b.button("Move", key=f"mv_{t['id']}_{slot['date']}"):
                        if reschedule_task(str(day), t["id"], slot["date"]):
                            st.success(f"Moved to {slot['day_name']}.")
                            st.rerun()
