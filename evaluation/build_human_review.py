"""Create a human-review worksheet from the independent QA gold set."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
gold = json.loads((ROOT / 'evaluation' / 'qa_gold_v1.json').read_text(encoding='utf-8'))
out = ROOT / 'evaluation' / 'qa_human_review_v1.jsonl'
with out.open('w', encoding='utf-8') as f:
    for q in gold['questions']:
        row = {
            'id': q['id'], 'question': q['question'], 'category': q['category'], 'difficulty': q['difficulty'],
            'gold_answer': q['gold_answer'], 'system_answer': None,
            'correctness_0_3': None, 'completeness_0_3': None, 'faithfulness_0_3': None,
            'citation_correct_0_1': None, 'review_notes': ''
        }
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
print(f'created {out.relative_to(ROOT)} with {len(gold["questions"])} rows')
