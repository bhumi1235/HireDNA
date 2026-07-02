import sys, json
sys.path.insert(0, 'backend')
from scoring import score_title_career, score_skills, score_experience, score_behavioral_multiplier, MUST_HAVE_SKILLS, _skill_matches_target

with open('India_runs_data_and_ai_challenge/sample_candidates.json', encoding='utf-8') as f:
    samples = json.load(f)

# Debug candidate 1 - Backend Engineer with NLP/ML skills
c = samples[0]
print("Candidate:", c['candidate_id'], c['profile']['current_title'])
print("Skills:", [s['name'] for s in c['skills']])
print()
print("Must-have skill matches:")
for target in MUST_HAVE_SKILLS:
    for s in c['skills']:
        if _skill_matches_target(s['name'].lower(), target):
            print(f"  MATCH: candidate '{s['name']}' -> target '{target}'")
