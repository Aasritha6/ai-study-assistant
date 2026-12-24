# AI Study Assistant

A Streamlit study assistant that answers questions from your own notes, quizzes you, and plans your study time around your weak subjects and exam dates.

**[Live demo](https://ai-study-assistant-i1x3.onrender.com)** · [Portfolio](https://portfolio-coral-two-53.vercel.app)

[![tests](https://github.com/Aasritha6/ai-study-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Aasritha6/ai-study-assistant/actions/workflows/tests.yml)

![An answer from the sample notes, with page numbers](docs/answer.png)

*A question about the sample notes, answered by a real model (`openai/gpt-oss-120b` on Groq).*

Built for the AI & Knowledge Representation course (Spring 2026), IIIT Sri City.

## Try it in a minute

The demo runs on a free server, so the first load can take a minute.

1. Click "Use sample notes" in the sidebar.
2. Go to "Ask a doubt" and ask "What is the difference between flow control and congestion control?"
3. Go to "Quiz", type a topic such as "congestion control" and press "New quiz".
4. Go to "Timetable", add some free time and a few subjects, and see which rules decided the order.

## What it does

- **Notes, doubts, quiz, flashcards:** upload a PDF or text file. Doubts are answered from the best-matching parts of your notes, and the model is asked to cite pages.
- **Timetable:** enter your free time and subjects, for one day or for each day until an exam. It shows which rules decided the order, and warns you about subjects that don't fit.
- **Progress:** quiz scores, weak topics, streak, upcoming deadlines, and moving a missed task to another day.

## Use your own key

Nobody needs a key to try the live demo. After the free tries, the
sample notes show saved example answers, "Ask a doubt" shows the best-matching passages, and Timetable and
Progress still work. To carry on with the real model, open "Use your own
key" in the sidebar and add your own Groq key. The demo's limits then don't apply, and its own key is
never used for you, even if yours fails.

Your key is kept only in your browser session's memory on the server. It is passed along as a function
argument (`source_code/own_key.py`), and never put in a global variable, an environment variable, a shared
cache, a log or a file. A test lets two visitors use the app at the same time and checks which key every
request carried.

## Run it

Needs Python 3.12 (the version it is tested on).

```bash
pip install -r requirements.txt
cp .env.example .env            # optional: add your GROQ_API_KEY
streamlit run source_code/app.py
```

Without a key, the app runs in demo mode: Timetable and Progress work, "Ask a doubt" shows the best-matching passages, and the other pages show saved example answers for the sample notes in `samples/`.

Tests need no key: `pytest -q tests`

![Timetable page, run without an API key](docs/timetable.png)

*The timetable page without an API key, so the last column shows the plain schedule.*

## Results

From `python tests/measure_scheduler.py`. These check the scheduler only; answer and quiz quality have not been measured.

| Case | Result |
|------|--------|
| 2 equal subjects, 2 free hours | 50 min each |
| 3 equal subjects, 2 free hours | 50, 25 and 25 min |
| 4 equal subjects, 2 free hours | 25 min each |
| 5 equal subjects, 2 free hours | 4 get 25 min, the 5th is named in a warning |
| 1000 random plans (2-6 subjects, 1-6 hours) | 847 fit every subject, 153 warned about the ones left out, 0 dropped a subject silently |

## How it works

**Retrieval (`retrieval.py`).** The PDF is split into sentence-aligned chunks that never cross a page, and chunks are ranked with BM25, a keyword ranking formula written out in the file. Notes and flashcards have no question to search for, so they use chunks sampled evenly across the document.

**Quiz and flashcards (`quiz_engine.py`, `llm.py`).** The LLM returns JSON. `llm.py` finds the list even inside code fences and drops malformed questions. Wrong answers are saved by topic.

**Rule engine (`rule_engine.py`).** A small forward-chaining engine: rules read facts, add new facts, and later rules can use them. It makes one pass in a fixed order. "Days left" counts from the day being planned, so in a multi-day plan urgency rises as the date gets closer.

| rule | fires when | effect |
|------|-----------|--------|
| critical_exam | exam within 2 days, and average < 60% or no quiz yet | ×2.0 time, CRITICAL |
| weak_topic | quiz average < 60% | at least ×1.5 time |
| user_override | you say you're weak | at least ×1.3 time, unless quiz average ≥ 80% (quiz data wins) |
| deadline_urgency | deadline within 1 / 3 days | at least ×2.5 / ×1.8 time |
| well_prepared | preparedness ≥ 8 and not CRITICAL | ×0.7 time |
| cascade_critical | CRITICAL and weak (uses facts from earlier rules) | ×3.0 time, EMERGENCY |

**Scheduler (`timetable_agent.py`).** It is greedy: it fills your free time in ranked order and never goes back to improve an earlier choice.

1. Cut the free slots into 25-minute sessions (the last one in a slot can be 20-24), keeping a 10-minute break after every 50 minutes.
2. Give every subject one session, highest score first.
3. Give each remaining session to the subject with the highest score per session so far. With two or more subjects, none gets more than 60% of the sessions (rounded up).

The LLM then suggests what to do in each block. The tasks saved for tracking come from the scheduler, not from the LLM's text.

**Progress (`progress.py`).** One SQLite row per user, holding that user's data as JSON.

## Known limits

- **No login.** Your first visit adds a random id to the page link, and that id is your account. Anyone with your link sees and can change your progress. If you open the site without it, you start empty.
- The database is a local file, so on a free server progress is lost when the app restarts.
- Model calls are limited per visitor and per day (`source_code/limits.py`). A visitor is recognised by a hash of their IP address, so people on one network share a limit.
- If you have the same link open in two tabs and save at the same moment, the last save wins.
- Scanned PDFs have no text to read. The app tells you, but it does not do OCR.
- BM25 matches words, not meaning, so a question phrased very differently from your notes can miss.
- The LLM is told to copy the times into its table, but nothing checks that it did. The Today tab always shows the scheduler's times.
- Free slots that overlap are not merged, so they can double-book you.

## Layout

```
source_code/
  app.py              Streamlit pages
  retrieval.py        PDF pages -> chunks -> BM25
  llm.py              Groq client, JSON extraction and validation
  prompts.py          all prompts
  quiz_engine.py      quiz state and scoring
  rule_engine.py      forward chaining
  timetable_agent.py  session sharing + greedy scheduler + LLM suggestions
  progress.py         SQLite progress store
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
