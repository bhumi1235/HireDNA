import csv
with open('outputs/submission.csv', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
print('TOP 10 RANKED CANDIDATES:')
print('-' * 80)
for r in rows[:10]:
    rank = r["rank"]
    cid = r["candidate_id"]
    score = r["score"]
    reason = r["reasoning"][:75]
    print(f'  #{rank:>3}  {cid}  score={score}')
    print(f'       {reason}')
print()
print(f'Total rows: {len(rows)}')
