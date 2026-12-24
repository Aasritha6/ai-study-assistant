# All LLM prompts in one place.

# ──B — Quiz generation ────────────────────────────────────────────────

QUIZ_PROMPT = """
Write EXACTLY 10 multiple-choice questions that test understanding of the material below,
not just recall of single words. Each must have one clearly correct option.

Return ONLY JSON:
[
  {{
    "question": "...",
    "options": {{
      "A": "...",
      "B": "...",
      "C": "...",
      "D": "..."
    }},
    "answer": "A",
    "topic": "...",
    "explanation": "..."
  }}
]

Context:
{context}
"""

#  B — Flashcard generation ──────────────────────────────────────────

FLASHCARD_PROMPT = """
You are a flashcard generator. From the study material below,
extract the 8 most important concepts.

Return ONLY a valid JSON array. No extra text.

Format:
[
  {{
    "question": "Short question on one side of the card",
    "answer": "Concise answer for the other side"
  }}
]

Study material:
{context}
"""

# A — Note maker ─────────────────────────────────────────────────────

NOTE_MAKER_PROMPT = """Turn the study material below into revision notes.

Rules:
1. Use ## for topics and ### for subtopics, bullet points for content.
2. Keep the original terms and definitions; reword only to make them simpler.
3. Never skip formulas, steps of a procedure or worked examples.
4. Where a topic compares things or has layers/steps, put a markdown table right there in that section.
5. No introduction or closing line, just the notes.

Material (page numbers in brackets):
{context}"""

# ── A — Doubt answering ────────────────────────────────────────────────

DOUBT_PROMPT = """Answer the question using only the study material below.
After each point, cite the page it came from like (p. 3).
If the material does not cover it, say exactly: "This isn't covered in your uploaded notes."

Question: {question}

Material:
{context}"""

# ── C — Timetable (simple fallback prompt) ─────────────────────────────

TIMETABLE_PROMPT = """You are an expert study planner.
Create a {days}-day study timetable for a student with {hours} hours per day.
Subjects: {subjects}
Weak topics that need extra time: {weak_topics}

Rules:
- Allocate more time to weak topics
- Include short breaks
- Output a clean markdown table with columns: Day | Time | Subject | Task
"""
