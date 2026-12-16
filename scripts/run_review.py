"""Paired-review experiment for the tasks implemented in verifront/review/tasks (NSW, meta-research).

Each task: frontier and Mini candidates, then ordinary, placebo and diagnostic review by the frontier from each
candidate. Writes review_outcomes.csv (task, generator, condition, initial_status, terminal_status, Y) and the gap
closure with its task bootstrap (verifront.analysis.review_stats).
NSW data: Dehejia-Wahba files nswre74_treated/control, psid_controls, cps_controls (columns as in nsw.py).
Meta-research data: CSV with study, discipline, original_effect, replication_effect.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from verifront.llm import Ledger, ModelPool
from verifront.review.panel import generate_candidate, review
from verifront.review.tasks.nsw import NSW
from verifront.review.tasks.meta_research import MetaResearch
from verifront.analysis.review_stats import decomposition, gamma_bootstrap

ap = argparse.ArgumentParser()
ap.add_argument('--nsw', help='CSV with NSW treated and controls (treat column)'); ap.add_argument('--psid'); ap.add_argument('--cps')
ap.add_argument('--meta', help='CSV of paired original/replication effects')
ap.add_argument('--out', default='outputs/review')
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
pool = ModelPool.from_env(Ledger(out / 'ledger.csv'))
tasks = []
if a.nsw:
    tasks.append(NSW(pd.read_csv(a.nsw), pd.read_csv(a.psid), pd.read_csv(a.cps)))
if a.meta:
    tasks.append(MetaResearch(pd.read_csv(a.meta)))
rows = []
for t in tasks:
    for g in ('F', 'Mini'):
        cand = generate_candidate(t, pool, g, dict(scope='review', workflow_id=f'{t.name}-{g}', arm=g, phase='candidate'))
        for cond in ('ordinary', 'placebo', 'diagnostic'):
            r = review(t, cand, cond, pool, dict(scope='review', workflow_id=f'{t.name}-{g}-{cond}', arm=g, phase=cond))
            rows.append(dict(task=t.name, generator=g, **{k: r[k] for k in ('condition', 'initial_status', 'terminal_status', 'Y')}))
R = pd.DataFrame(rows); R.to_csv(out / 'review_outcomes.csv', index=False)
print(decomposition(R).to_string(index=False)); print(gamma_bootstrap(R[R.condition != 'placebo']))
