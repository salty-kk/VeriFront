"""Single-action substitution on ScienceAgentBench states (frontier resampling, Mini, DeepSeek).

Inputs: --states CSV with columns task, parent_path, stage_no, j, label, step_type (from select_states on annotated
parent trajectories), --bench-dir with the unpacked ScienceAgentBench datasets and eval_programs, --annotations CSV
(key, step_type, F1-F6, merged as in verifront.experiments.annotation). Outputs branches.csv and arm_counts.csv.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from verifront.config import RunConfig
from verifront.llm import Ledger, ModelPool
from verifront.benchmarks import sab
from verifront.experiments.substitution import StateSpec, run_branch, arm_table

ap = argparse.ArgumentParser()
ap.add_argument('--states', required=True); ap.add_argument('--bench-dir', required=True)
ap.add_argument('--annotations', required=True); ap.add_argument('--repeats', type=int, default=4)
ap.add_argument('--out', default='outputs/substitution')
a = ap.parse_args()
out, bench = Path(a.out), Path(a.bench_dir)
cfg = RunConfig()
pool = ModelPool.from_env(Ledger(out / 'ledger.csv'))
tasks = sab.load_tasks(cache=out / 'sab_tasks.json')
S = pd.read_csv(a.states)
rows = []
for r in S.itertuples():
    t = tasks[int(r.task)]
    spec = StateSpec(int(r.task), Path(r.parent_path), int(r.stage_no), int(r.j), r.label, r.step_type, sab.REPOSITORIES[int(r.task)])
    for arm in ('F', 'Mini', 'DS'):
        for rep in range(1, a.repeats + 1):
            rows.append(run_branch(spec, arm, rep, sab.task_inputs(t, bench), lambda ws: sab.evaluate(t, ws, bench), pool, cfg, out / 'branches'))
            pd.DataFrame(rows).to_csv(out / 'branches.csv', index=False)
B = pd.DataFrame(rows)
st = B.drop_duplicates('key')[['key', 'step_no']].assign(parent_stamp=lambda d: d.key.str.split('@').str[1],
                                                         repository=lambda d: d.key.str.extract(r't(\d+)s')[0].astype(int).map(sab.REPOSITORIES))
arm_table(B, st, pd.read_csv(a.annotations)).to_csv(out / 'arm_counts.csv', index=False)
print('wrote', out / 'arm_counts.csv')
