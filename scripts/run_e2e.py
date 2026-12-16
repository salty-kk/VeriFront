"""Run the prospective end-to-end experiment (arms A-E, NT01-NT12, 8 replicates) with real model APIs.

Requires OPENAI_API_KEY (GPT-5.5, GPT-5.4-mini) and AI_GATEWAY_API_KEY (DeepSeek-V3.2 via Vercel AI Gateway).
Writes Supplementary Data 2-4 and the request ledger to --out; analyse with figures/analysis/e2e.py.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verifront.config import RunConfig
from verifront.llm import Ledger, ModelPool
from verifront.e2e import run

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='outputs/e2e')
ap.add_argument('--tasks', nargs='*')
ap.add_argument('--replicates', type=int, default=8)
a = ap.parse_args()
out = Path(a.out)
pool = ModelPool.from_env(Ledger(out / 'ledger.csv'))
run.run(pool, out, a.tasks, a.replicates, RunConfig())
print('wrote', out)
