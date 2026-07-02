import sys
sys.path.insert(0, "backend")
from ranker import honeypot_filter
import json

samples = []
with open("India_runs_data_and_ai_challenge/candidates.jsonl", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 20000:
            break
        samples.append(json.loads(line))

before = len(samples)
after_list = honeypot_filter(samples)
after = len(after_list)
print(f"Before: {before} | After: {after} | Removed: {before - after}")

ids = {c["candidate_id"] for c in after_list}
print("CAND_0011687 removed:", "CAND_0011687" not in ids)
