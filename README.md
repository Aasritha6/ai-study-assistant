# StudyChingu

A study assistant that works from your own notes. Upload a PDF and it makes revision
notes, answers doubts with page citations, quizzes you, and builds a study timetable
that gives more time to the subjects your quiz results say you're weak in.

Built for the AI & Knowledge Representation course (Spring 2026), IIIT Sri City.
Live demo: https://studychingu.streamlit.app/

## What's inside

**Retrieval (`source_code/retrieval.py`).** The PDF is read page by page and split into
sentence-aligned chunks that never cross a page, so answers can cite pages. Chunks are
ranked with BM25, implemented from scratch: rare terms count more (idf), repeating a word
has diminishing returns, and long chunks aren't favoured just for being long. Tasks with
no question (notes, flashcards) use chunks sampled evenly across the whole document
instead of only the first pages.

**Quiz and flashcards.** The LLM returns JSON; `llm.py` pulls the list out even when it's
wrapped in code fences and drops malformed questions instead of crashing mid-quiz. Wrong
answers are saved per topic in `data/progress.json`.

**Rule engine (`source_code/rule_engine.py`).** Forward chaining over working memory.
Facts come from quiz history and what you enter (level, preparedness, deadline). Rules:

| rule | fires when | effect |
|------|-----------|--------|
| critical_exam | exam within 2 days and average < 60% | ×2.0 time, CRITICAL |
| weak_topic | quiz average < 60% | ×1.5 time |
| user_override | you say you're weak | ×1.3 time, unless quiz average ≥ 80% (quiz data wins) |
| deadline_urgency | deadline within 1 / 3 days | ×2.5 / ×1.8 time |
| well_prepared | preparedness ≥ 8 and not CRITICAL | ×0.7 time (min ×0.5) |
| cascade_critical | CRITICAL and weak (reads facts from earlier rules) | ×3.0 time, EMERGENCY |

Every firing is logged and shown under the timetable as "why this order".

**Scheduler (`source_code/timetable_agent.py`).** Free minutes are split in proportion
to rule-engine scores (at least 20 min per subject, at most 60% to one). Then a greedy
pass places 50-minute blocks into your free slots with a 10-minute break after 50 minutes
and a 20-minute break after 100, splitting a subject across slots when it doesn't fit.
The LLM only fills in *what to do* in each block; it never changes the times. If the API
is down you still get the schedule.

**Progress.** Quiz scores over time, weak topics, streak, completed vs missed tasks, and
one-click rescheduling of a missed task to the emptiest day in the next week.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env            # add your GROQ_API_KEY
streamlit run source_code/app.py
pytest -q tests                 # 13 tests: retrieval, JSON parsing, rule engine, scheduler
```

On Streamlit Cloud put the key in `.streamlit/secrets.toml` (see the `.example` file).

## Layout

```
source_code/
  app.py              Streamlit pages
  retrieval.py        PDF pages -> chunks -> BM25
  llm.py              Groq client, JSON extraction and validation
  prompts.py          all prompts
  quiz_engine.py      quiz state and scoring
  rule_engine.py      forward chaining
  timetable_agent.py  allocation + block scheduler + LLM tasks
  progress.py         JSON progress store
tests/
```

## Team

| Person | Role | Files owned |
|--------|------|------------|
| Sevitha | CSS + RAG + Notes + Doubt | RAG pipeline |
| Madhu Sravani | Quiz + Flashcards + Prompts | quiz_engine.py, prompts.py, final deliverables |
| Aasrita | UI + Timetable + Progress + Deploy | app.py, rule_engine.py, timetable_agent.py, progress.py |

## AI tool usage declaration

- **Claude (Anthropic):** used for project planning, initial scaffolding and debugging. Core logic written by the team.
- **Groq / Llama 3.3:** used inside the application at runtime.
