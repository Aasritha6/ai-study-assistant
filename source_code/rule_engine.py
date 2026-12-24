"""Forward-chaining rule engine that decides how much study time each subject gets.

Facts come from the progress store (quiz averages, weak topics, deadlines) and
from what the student enters (level, preparedness, deadline). Each rule checks
its condition against working memory and, if it fires, asserts new facts there,
mainly a time multiplier. Later rules can read facts asserted by earlier ones
(rule_cascade_critical needs both CRITICAL and is_weak). Every firing is logged
so the UI can show why a subject was ranked where it was.
"""

from datetime import date
from progress import get_average_score


# ─────────────────────────────────────────────────────────────────────────────
# WORKING MEMORY — the agent's current belief state
# Starts empty, gets populated by facts + rule firings
# ─────────────────────────────────────────────────────────────────────────────

class WorkingMemory:
    def __init__(self):
        self.facts = {}       # fact_name → value
        self.fired_rules = [] # log of which rules fired (for UI display)

    def assert_fact(self, key: str, value):
        self.facts[key] = value

    def get(self, key, default=None):
        return self.facts.get(key, default)

    def has(self, key) -> bool:
        return key in self.facts

    def log_rule(self, rule_name: str, reason: str):
        self.fired_rules.append({"rule": rule_name, "reason": reason})


# ─────────────────────────────────────────────────────────────────────────────
# PRODUCTION RULES — each rule is: IF condition THEN assert new fact
# Each rule is IF condition THEN assert facts (a Horn clause).
# Each rule is a Horn clause: body → head
# ─────────────────────────────────────────────────────────────────────────────

def rule_critical_exam(wm: WorkingMemory, subject: str, task_type: str, exam_date: date, on_date: date):
    """
    RULE: IF subject has exam AND it is 0-2 days after on_date
             AND (score < 60 OR no quiz taken yet)
          THEN assert CRITICAL priority
    on_date is the day being planned, which in a weekly plan is not always today.
    """
    if task_type != "exam" or exam_date is None:
        return False

    avg       = get_average_score(subject)
    days_left = (exam_date - on_date).days
    if 0 <= days_left <= 2 and (avg is None or avg < 60):
        wm.assert_fact(f"{subject}_priority", "CRITICAL")
        wm.assert_fact(f"{subject}_time_multiplier", 2.0)
        avg_text = "no quiz yet" if avg is None else f"avg {avg}%"
        wm.log_rule("critical_exam", f"{subject}: exam in {days_left}d, {avg_text}")
        return True
    return False


def rule_weak_topic(wm: WorkingMemory, subject: str):
    """
    RULE: IF quiz_average(subject) < 60%
          THEN assert WEAK flag AND increase time allocation
    """
    avg = get_average_score(subject)
    if avg is not None and avg < 60:
        wm.assert_fact(f"{subject}_is_weak", True)
        wm.assert_fact(f"{subject}_time_multiplier",
                       max(wm.get(f"{subject}_time_multiplier", 1.0), 1.5))
        wm.log_rule("weak_topic", f"{subject}: avg score {avg}% < 60%")
        return True
    return False


def rule_user_override(wm: WorkingMemory, subject: str, intellect: str):
    """
    RULE: IF user says intellect=weak AND subject not already CRITICAL
          THEN assert WEAK flag (user self-report)
    Agent override: if quiz data contradicts user, quiz data wins.
    """
    avg = get_average_score(subject)

    # Quiz data overrides self-report — this is the agent intelligence
    if avg is not None and avg >= 80 and intellect == "weak":
        wm.assert_fact(f"{subject}_self_report_overridden", True)
        wm.log_rule(
            "agent_override",
            f"{subject}: user says weak but quiz avg={avg}% — override applied"
        )
        return False  # rule did NOT fire — agent rejected user's claim

    if intellect == "weak" and not wm.has(f"{subject}_is_weak"):
        wm.assert_fact(f"{subject}_is_weak", True)
        wm.assert_fact(f"{subject}_time_multiplier",
                       max(wm.get(f"{subject}_time_multiplier", 1.0), 1.3))
        wm.log_rule("user_override", f"{subject}: self-reported as weak")
        return True
    return False


def rule_deadline_urgency(wm: WorkingMemory, subject: str, deadline: date, on_date: date):
    """
    RULE: IF deadline exists AND it is 0-3 days after on_date
          THEN assert URGENT and increase time multiplier
    """
    if deadline is None:
        return False

    days_left = (deadline - on_date).days
    if days_left < 0:
        return False
    if days_left <= 1:
        wm.assert_fact(f"{subject}_urgent", True)
        wm.assert_fact(f"{subject}_time_multiplier",
                       max(wm.get(f"{subject}_time_multiplier", 1.0), 2.5))
        wm.log_rule("deadline_urgency", f"{subject}: deadline {'today' if days_left == 0 else 'tomorrow'}")
        return True
    elif days_left <= 3:
        wm.assert_fact(f"{subject}_urgent", True)
        wm.assert_fact(f"{subject}_time_multiplier",
                       max(wm.get(f"{subject}_time_multiplier", 1.0), 1.8))
        wm.log_rule("deadline_urgency", f"{subject}: deadline in {days_left} days")
        return True
    return False


def rule_well_prepared(wm: WorkingMemory, subject: str, preparedness: int):
    """
    RULE: IF preparedness >= 8 AND no CRITICAL flag
          THEN reduce time allocation (student doesn't need much time here)
    """
    if preparedness is None:
        return False
    if preparedness >= 8 and not wm.get(f"{subject}_priority") == "CRITICAL":
        current = wm.get(f"{subject}_time_multiplier", 1.0)
        wm.assert_fact(f"{subject}_time_multiplier", max(0.5, current * 0.7))
        wm.log_rule("well_prepared", f"{subject}: preparedness {preparedness}/10 — reducing time")
        return True
    return False


def rule_cascade_critical(wm: WorkingMemory, subject: str):
    """
    RULE: IF subject is CRITICAL AND subject is WEAK
          THEN assert EMERGENCY — this subject must dominate the timetable
    This is a chained rule — fires only if two other rules already fired.
    Demonstrates rule chaining (key feature of forward chaining engines).
    """
    if (wm.get(f"{subject}_priority") == "CRITICAL" and
            wm.get(f"{subject}_is_weak")):
        wm.assert_fact(f"{subject}_time_multiplier", 3.0)
        wm.assert_fact(f"{subject}_status", "EMERGENCY")
        wm.log_rule(
            "cascade_critical",
            f"{subject}: EMERGENCY — critical exam + weak topic combined"
        )
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# FORWARD CHAINING ENGINE — runs all rules in order for each subject
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(subjects: list, on_date: date = None) -> WorkingMemory:
    """Run every rule once per subject, in a fixed order. on_date is the day being planned (default today)."""
    wm = WorkingMemory()
    on_date = on_date or date.today()

    for s in subjects:
        name         = s["subject"]
        avg = get_average_score(name)
        if avg is not None:
            wm.assert_fact(f"{name}_quiz_avg", avg)
        intellect    = s.get("intellect")
        preparedness = s.get("preparedness")
        deadline     = s.get("deadline_obj")

        rule_critical_exam(wm, name, s.get("task_type"), deadline, on_date)
        rule_weak_topic(wm, name)
        rule_user_override(wm, name, intellect)
        rule_deadline_urgency(wm, name, deadline, on_date)
        rule_well_prepared(wm, name, preparedness)
        rule_cascade_critical(wm, name)

        multiplier = wm.get(f"{name}_time_multiplier", 1.0)
        base_score = _base_score(s)
        final_score = round(base_score * multiplier)
        wm.assert_fact(f"{name}_final_score", final_score)

    return wm


def _base_score(subject_entry: dict) -> float:
    """Simple base score before rule multipliers are applied."""
    score = 10  # everyone starts at 10
    task_type = subject_entry.get("task_type", "general_study")
    if task_type == "exam":
        score += 20
    elif task_type == "assignment":
        score += 10
    return score


def working_memory_to_ranked(subjects: list, wm: WorkingMemory) -> list:
    """
    Convert working memory facts back into the ranked subject list
    that the greedy scheduler expects.
    """
    result = []
    for s in subjects:
        name = s["subject"]
        entry = dict(s)
        entry["score"]   = wm.get(f"{name}_final_score", 10)
        entry["reasons"] = _build_reason_string(name, wm)
        result.append(entry)

    return sorted(result, key=lambda x: x["score"], reverse=True)


def _build_reason_string(subject: str, wm: WorkingMemory) -> str:
    """Build a human-readable reason string from working memory facts."""
    parts = []
    if wm.get(f"{subject}_status") == "EMERGENCY":
        parts.append("EMERGENCY: critical exam + weak topic")
    elif wm.get(f"{subject}_priority") == "CRITICAL":
        parts.append("CRITICAL exam deadline")
    if wm.get(f"{subject}_is_weak"):
        avg = wm.get(f"{subject}_quiz_avg")
        parts.append(f"weak topic (avg {avg}%)" if avg is not None else "weak topic")
    if wm.get(f"{subject}_urgent"):
        parts.append("urgent deadline")
    if wm.get(f"{subject}_self_report_overridden"):
        parts.append("agent overrode self-report")
    return ", ".join(parts) if parts else "general study"