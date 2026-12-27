"""Create a 20-row manual IE error review sheet from layered report."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
report=json.loads((ROOT/'evaluation/ie_evaluation_report.json').read_text(encoding='utf-8'))
out=ROOT/'evaluation/ie_error_review_v1.jsonl'
rows=[]
for scope, data in report['reports'].items():
    if scope == 'final_neo4j_import': continue
    rows.append({'source':scope,'error_type':'','gold_mention_or_relation':'','system_mention_or_relation':'','severity':'','notes':''})
    if len(rows)>=20: break
while len(rows)<20: rows.append({'source':'','error_type':'','gold_mention_or_relation':'','system_mention_or_relation':'','severity':'','notes':''})
out.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in rows)+'\n',encoding='utf-8')
print('created',out.relative_to(ROOT),len(rows))
