"""Prints the numbers in the README results table. Run: python tests/measure_scheduler.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "source_code"))

from timetable_agent import build_time_blocks, subjects_left_out  # noqa: E402

for n in (2, 3, 4, 5):
    ranked = [{"subject": name, "score": 10} for name in "ABCDE"[:n]]
    blocks = build_time_blocks(ranked, ["09:00-11:00"])
    minutes = [sum(b["duration_mins"] for b in blocks if b["type"] == "study" and b["subject"] == s["subject"])
               for s in ranked]
    print(f"{n} equal subjects in 2 hours: {minutes} min, left out: {subjects_left_out(ranked, blocks)}")

rng = random.Random(0)
all_fit = lost = 0
for _ in range(1000):
    ranked = [{"subject": f"S{i}", "score": rng.randint(5, 90)} for i in range(rng.randint(2, 6))]
    ranked.sort(key=lambda s: s["score"], reverse=True)
    end = 9 * 60 + rng.randrange(60, 361, 15)
    blocks = build_time_blocks(ranked, [f"09:00-{end // 60:02d}:{end % 60:02d}"])
    placed = {b["subject"] for b in blocks if b["type"] == "study"}
    left_out = subjects_left_out(ranked, blocks)
    all_fit += not left_out
    lost += len(placed) + len(left_out) != len(ranked)
print(f"1000 random plans (2-6 subjects, 1-6 hours): {all_fit} fit everyone, "
      f"{1000 - all_fit} left someone out and said so, {lost} lost a subject silently")
