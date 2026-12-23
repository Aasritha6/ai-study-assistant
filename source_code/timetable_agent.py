"""Builds a study timetable.

1. rule_engine ranks subjects and gives each a priority score.
2. cut_into_sessions cuts the free slots into 25-minute sessions, with a
   10-minute break kept free after every 50 minutes.
3. share_sessions gives every subject one session, then shares the rest by score.
4. build_time_blocks fills the sessions greedily in ranked order. Subjects that
   can't fit are returned by subjects_left_out so the UI can warn about them.
5. The LLM suggests what to do in each block. The saved tasks come from the
   scheduler, not from the LLM's text. If the API fails the plain schedule is shown.
"""

import math
from datetime import date, datetime, timedelta

import groq  # pyright: ignore[reportMissingImports]

from progress import get_weak_topics, get_average_score
from rule_engine import run_inference, working_memory_to_ranked


# ─────────────────────────────────────────────────────────────────────────────
# PRIORITY SCORING
# ─────────────────────────────────────────────────────────────────────────────

def score_and_rank_subjects(subject_entries: list, on_date: date = None) -> tuple:
    """
    Run the forward chaining rule engine over all subjects and return:
      - ranked_subjects : list of subject dicts with 'score' and 'reasons' populated
      - working_memory  : the WorkingMemory object (for UI display of fired rules)
    """
    wm = run_inference(subject_entries, on_date)
    ranked = working_memory_to_ranked(subject_entries, wm)
    return ranked, wm


# ─────────────────────────────────────────────────────────────────────────────
# SESSIONS AND SHARING
# ─────────────────────────────────────────────────────────────────────────────

SESSION_MINS     = 25   # a subject gets whole sessions, so 25 min is its usual minimum
MIN_SESSION_MINS = 20   # the end of a slot can hold a slightly shorter session
STUDY_CHUNK_MINS = 50   # break after this much study in a row
BREAK_MINS       = 10
MAX_SHARE        = 0.60


def cut_into_sessions(slot_start: datetime, slot_end: datetime) -> list:
    """
    Cut one free slot into (start, end) study sessions, leaving a 10-minute gap
    after every 50 minutes. Breaks are reserved here, before any subject is placed.
    """
    sessions = []
    cursor   = slot_start
    studied  = 0
    while True:
        if studied == STUDY_CHUNK_MINS:
            cursor += timedelta(minutes=BREAK_MINS)
            studied = 0
        mins_left = (slot_end - cursor).total_seconds() // 60
        if mins_left < MIN_SESSION_MINS:
            return sessions
        length = min(SESSION_MINS, mins_left)
        end    = cursor + timedelta(minutes=length)
        sessions.append((cursor, end))
        cursor   = end
        studied += length


def share_sessions(ranked_subjects: list, total_sessions: int) -> list:
    """
    Decide how many sessions each subject gets, in ranked order.
    First everyone gets one, highest score first. Each session left over goes to the
    subject with the highest score per session it already has. With two or more
    subjects, none can take more than 60% of the sessions (rounded up).
    """
    counts = [1 if i < total_sessions else 0 for i in range(len(ranked_subjects))]
    if not counts:
        return counts

    limit = total_sessions if len(counts) == 1 else math.ceil(total_sessions * MAX_SHARE)
    for _ in range(total_sessions - sum(counts)):
        open_subjects = [i for i in range(len(counts)) if counts[i] < limit]
        neediest = max(open_subjects, key=lambda i: ranked_subjects[i]["score"] / counts[i])
        counts[neediest] += 1
    return counts


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(dt: datetime) -> str:
    return dt.strftime("%H:%M")


def _parse_slot(slot_str: str) -> tuple:
    start_str, end_str = slot_str.strip().split("-")
    start = datetime.strptime(start_str.strip(), "%H:%M")
    end   = datetime.strptime(end_str.strip(),   "%H:%M")
    return start, end


def _block(start: datetime, end: datetime, kind: str, subject: str) -> dict:
    return {
        "start":         _fmt(start),
        "end":           _fmt(end),
        "type":          kind,
        "subject":       subject,
        "duration_mins": int((end - start).total_seconds() // 60),
        "task_type":     kind,
        "reasons":       "",
        "deadline":      None,
    }


def build_time_blocks(ranked_subjects: list, free_slots: list) -> list:
    """
    Greedy scheduler: walk through the sessions in time order and give them to the
    subjects in ranked order. It never goes back to improve an earlier choice.
    free_slots: list of strings like ['09:00-11:00', '14:00-16:00']
    """
    parsed_slots = []
    for s in free_slots:
        try:
            start, end = _parse_slot(s)
        except ValueError:
            continue
        if end > start:
            parsed_slots.append((start, end))

    sessions_by_slot = [cut_into_sessions(start, end) for start, end in parsed_slots]
    counts = share_sessions(ranked_subjects, sum(len(sessions) for sessions in sessions_by_slot))
    queue  = [s for s, count in zip(ranked_subjects, counts) for _ in range(count)]

    blocks = []
    for (slot_start, slot_end), sessions in zip(parsed_slots, sessions_by_slot):
        header = _block(slot_start, slot_end, "slot_header", f"Free window: {_fmt(slot_start)} – {_fmt(slot_end)}")
        header["duration_mins"] = 0
        blocks.append(header)

        previous_end = slot_start
        for start, end in sessions:
            if not queue:
                break
            subject = queue.pop(0)
            if start > previous_end:
                blocks.append(_block(previous_end, start, "break", "Break"))
            last = blocks[-1]
            if last["type"] == "study" and last["subject"] == subject["subject"]:
                last["end"] = _fmt(end)
                last["duration_mins"] += int((end - start).total_seconds() // 60)
            else:
                block = _block(start, end, "study", subject["subject"])
                block["task_type"] = subject.get("task_type", "general_study")
                block["reasons"]   = subject.get("reasons", "")
                block["deadline"]  = subject.get("deadline")
                blocks.append(block)
            previous_end = end

    return blocks


def subjects_left_out(ranked_subjects: list, blocks: list) -> list:
    """Subjects that got no study block because there wasn't enough free time."""
    placed = {b["subject"] for b in blocks if b["type"] == "study"}
    return [s["subject"] for s in ranked_subjects if s["subject"] not in placed]


# ─────────────────────────────────────────────────────────────────────────────
# LLM: WHAT TO DO IN EACH BLOCK
# ─────────────────────────────────────────────────────────────────────────────

def _build_prompt(blocks: list, weak_topics: list) -> str:
    subject_names = [b["subject"] for b in blocks if b["type"] == "study"]
    weak_names = [w[0] for w in weak_topics if w[0] in subject_names]

    block_lines = ""
    for b in blocks:
        if b["type"] == "slot_header":
            block_lines += f"\n  [{b['subject']}]\n"
        elif b["type"] == "break":
            block_lines += f"  - {b['start']}–{b['end']} | BREAK ({b['duration_mins']} min)\n"
        else:
            flag = " ← WEAK TOPIC" if b["subject"] in weak_names else ""
            block_lines += (
                f"  - {b['start']}–{b['end']} | {b['subject']} "
                f"({b['duration_mins']} min, {b['task_type'].replace('_', ' ')}){flag}\n"
            )

    weak_block = (
        f"Subjects flagged as weak by quiz performance: {', '.join(weak_names)}"
        if weak_names else "No weak subjects flagged yet."
    )

    return f"""You are an expert study coach. The TIME SLOTS below were generated by a scheduling algorithm — do NOT change any times, durations, or subject order.

Your only job: write one specific, actionable study task for each study block (one sentence each).

{weak_block}

TIMETABLE (algorithm-generated):
{block_lines}

Output a Markdown table with exactly these four columns:
| Time | Subject | Duration | What to do |

Rules:
- Copy the Time, Subject, and Duration columns exactly as shown — do not modify them
- For BREAK rows: "What to do" = "Rest, stretch, or drink water"
- For slot_header rows: skip them entirely — do not include them in the table
- For weak topics: suggest targeted practice (e.g. "Attempt 5 past-paper questions on Limits")
- For exam prep: suggest practice over passive reading
- For assignments: focus on the specific deliverable
- Output ONLY the markdown table — no intro text, no notes after
"""


def plain_table(blocks: list) -> str:
    lines = [
        "| Time | Subject | Duration | What to do |",
        "|------|---------|----------|------------|"
    ]
    for b in blocks:
        time = f"{b['start']}–{b['end']}"
        if b["type"] == "break":
            lines.append(f"| {time} | Break | {b['duration_mins']} min | Rest, stretch, or drink water |")
        elif b["type"] == "study":
            lines.append(f"| {time} | {b['subject']} | {b['duration_mins']} min | Study {b['subject']} |")
    return "\n".join(lines)


def personalise_with_llm(blocks: list, api_key: str) -> str:
    if not any(b["type"] == "study" for b in blocks):
        return "_No study session fits. Each one needs at least 20 free minutes._"
    if not api_key:
        return plain_table(blocks) + "\n\n> No API key set; showing the plain schedule."

    weak_topics = get_weak_topics()
    prompt      = _build_prompt(blocks, weak_topics)

    try:
        client = groq.Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise study coach. Follow instructions exactly. Output only what is asked."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.4,
            max_tokens=1500,
        )

        return response.choices[0].message.content

    except Exception as e:
        return plain_table(blocks) + f"\n\n> LLM unavailable ({e}); showing the plain schedule."


# ─────────────────────────────────────────────────────────────────────────────
# WEEKLY MODE (each day has its own slots and subjects)
# ─────────────────────────────────────────────────────────────────────────────

def build_weekly_plan(
    daily_config: dict,
    exam_date: date,
    api_key: str,
) -> tuple:
    """
    Generate a week's worth of timetables, one section per day.

    daily_config: dict keyed by date string, each value is:
      {
        "subject_entries": [...],   # subjects for that specific day
        "free_slots": [...]         # time slots for that specific day
      }

    The rule engine runs once per day with that day's date, so urgency
    rises as a deadline gets closer.

    Returns (full_markdown, all_blocks_by_date, fired_rules, left_out)
    """
    today     = date.today()
    days_left = max((exam_date - today).days, 1)
    output    = ""
    all_blocks = {}
    fired_rules = []
    left_out    = []

    for i in range(days_left):
        current_day = today + timedelta(days=i)
        date_str    = str(current_day)
        day_label   = current_day.strftime("%A, %d %B")

        # Get this day's config — fall back to empty if not configured
        day_cfg          = daily_config.get(date_str, {})
        day_subjects     = day_cfg.get("subject_entries", [])
        day_slots        = day_cfg.get("free_slots", [])

        # Skip days with no configuration
        if not day_subjects or not day_slots:
            output += f"\n## {day_label}\n\n_No subjects or slots configured for this day._\n"
            continue

        ranked_subjects, wm = score_and_rank_subjects(day_subjects, current_day)
        for r in wm.fired_rules:
            fired_rules.append({"rule": r["rule"], "reason": f"{day_label}: {r['reason']}"})

        blocks = build_time_blocks(ranked_subjects, day_slots)
        all_blocks[date_str] = blocks
        for name in subjects_left_out(ranked_subjects, blocks):
            left_out.append(f"{name} ({day_label})")

        output += f"\n## {day_label}\n\n"
        output += personalise_with_llm(blocks, api_key)
        output += "\n"

    return output, all_blocks, fired_rules, left_out


# ─────────────────────────────────────────────────────────────────────────────
# ONE-DAY MODE
# ─────────────────────────────────────────────────────────────────────────────

def generate_timetable(subject_entries: list, free_slots: list, api_key: str) -> tuple:
    """
    Plan today:
      1. rule engine ranks the subjects
      2. greedy scheduler turns the ranking and free slots into time blocks
      3. the LLM suggests what to do in each block

    Returns (markdown_string, blocks, fired_rules, left_out).
    """
    ranked_subjects, wm = score_and_rank_subjects(subject_entries)
    blocks   = build_time_blocks(ranked_subjects, free_slots)
    markdown = personalise_with_llm(blocks, api_key)
    return markdown, blocks, wm.fired_rules, subjects_left_out(ranked_subjects, blocks)


def parse_blocks_to_tasks(blocks: list) -> list:
    """Turn study blocks into tasks for progress.py. Breaks are left out because nobody ticks them off."""
    return [
        {
            "start_time":       b["start"],
            "subject":          b["subject"],
            "task_type":        b["task_type"],
            "duration_mins":    b["duration_mins"],
            "deadline":         b.get("deadline"),
            "completed":        False,
            "rescheduled_from": None,
        }
        for b in blocks
        if b["type"] == "study"
    ]