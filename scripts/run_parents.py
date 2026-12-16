"""Generate frontier parent trajectories for the ScienceAgentBench primary tasks (input to state selection)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verifront.config import RunConfig
from verifront.llm import Ledger, ModelPool
from verifront.agent.loop import Trajectory, SYSTEM, run_agent, prepare_workspace
from verifront.benchmarks import sab

ap = argparse.ArgumentParser()
ap.add_argument('--bench-dir', required=True); ap.add_argument('--parents', type=int, default=2)
ap.add_argument('--out', default='outputs/parents')
a = ap.parse_args()
out, bench, cfg = Path(a.out), Path(a.bench_dir), RunConfig()
pool = ModelPool.from_env(Ledger(out / 'ledger.csv'))
for tid, t in sab.load_tasks(cache=out / 'sab_tasks.json').items():
    for i in range(a.parents):
        run_id = f'{tid}-parent{i + 1}'
        ws = out / 'workspaces' / run_id
        prepare_workspace(ws, sab.task_inputs(t, bench))
        tr = run_agent(Trajectory(str(tid), run_id, SYSTEM, t.user_message()), ws, pool, lambda j: 'F', cfg,
                       ctx=dict(scope='parent', workflow_id=run_id, arm='F'))
        tr.meta['success'], tr.meta['eval_log'] = sab.evaluate(t, ws, bench)
        tr.save(out / 'trajectories' / f'{run_id}.json')
        print(run_id, 'success' if tr.meta['success'] else 'failure')
