"""Optional local export. Requires the original archive next to LaTeX/."""
import csv, json
from pathlib import Path
project=Path(__file__).resolve().parents[1]
root=project.parent
def read(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f]
def panel(directory):
    files=[]
    for f in (root/directory).glob('samples*.jsonl'):
        rows=[r for r in read(f) if r['filter']=='strict-match']
        if len(rows)==256:
            files.append({r['doc']['case_id']:r for r in rows})
    p,=files
    assert len(p)==256
    return p
a=panel('Task1_A1_R1_20261207/09_DELIVERY/R1/06_EVAL/metrics')
b=panel('Task1_C1_PRO6000_20261206/07_METRICS/eval_r3/samples')
core={j['case_id'] for j in read(root/'C3_U0_CORE64_PANEL_20261206.jsonl')}
assert len(core)==64 and a.keys()==b.keys() and core<set(a)
data=[]
for i in a:
    assert all(a[i][k]==b[i][k] for k in ['target','target_hash','arguments','doc_hash','prompt_hash'])
    data.append((int(i in core),int(a[i]['exact_match']),int(b[i]['exact_match'])))
with open(project/'data/paired256.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['core64','R1','C1'])
    w.writerows(data)
