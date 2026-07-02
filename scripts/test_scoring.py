import sys, json
sys.path.insert(0, 'backend')
from scoring import score_title_career, score_skills, score_experience, score_behavioral_multiplier

with open('India_runs_data_and_ai_challenge/sample_candidates.json', encoding='utf-8') as f:
    samples = json.load(f)

print("Scoring smoke test on 5 sample candidates:\n")
for c in samples[:5]:
    cid   = c['candidate_id']
    title = c['profile']['current_title']
    tc    = score_title_career(c)
    sk    = score_skills(c)
    exp   = score_experience(c)
    beh   = score_behavioral_multiplier(c)
    print(f"{cid}  title={title:<30} tc={tc:.2f} sk={sk:.2f} exp={exp:.2f} beh={beh:.2f}")
