"""Run the prospective experiment and write Supplementary Data 2-4 in the published schema."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from .evaluator import read_artifact, evaluate
from .tasks import load_tasks
from .workflow import Workflow, STATUS, PH
from ..config import RunConfig, MODELS

STRATEGY = dict(A='同期Frontier', B='单次委派', C='双专员委派', D='检查与修复', E='检查修复与风险复核')


def risk_units(tasks, replicates, n_units=24, seed=20261214):
    rng = np.random.default_rng(seed)
    units = [f'{t}-R{r:02d}' for t in tasks for r in range(1, replicates + 1)]
    return set(rng.choice(units, n_units, replace=False))


def run(pool, out: Path, task_ids=None, replicates=8, cfg=RunConfig(), n_risk=24):
    tasks = load_tasks()
    task_ids = task_ids or sorted(tasks)
    risky = risk_units(task_ids, replicates, min(n_risk, len(task_ids) * replicates))
    sd2, sd3 = [], []
    for t in task_ids:
        task = tasks[t]
        assert task.check_input(), f'{t}: input checksum mismatch'
        for rep in range(1, replicates + 1):
            unit = f'{t}-R{rep:02d}'
            wf = Workflow(task, unit, pool, cfg, out / 'workspaces')
            cand = wf.candidates()
            arts = {}
            for arm in 'ABC':
                ws, cnt = wf.execute(arm, None if arm == 'A' else cand)
                art = read_artifact(ws); ok, _ = evaluate(t, art)
                arts[arm] = (ws, art, ok)
                sd2.append(dict(workflow_id=f'{unit}-{arm}', paired_unit_id=unit, arm=arm, strategy=STRATEGY[arm],
                                task_id=t, dataset=task.dataset, replicate=rep,
                                candidate_id='' if arm == 'A' else cand['candidate_id'], initial_status=STATUS[ok],
                                terminal_status=STATUS[ok], correct_delivery=int(ok), wrong_delivery=int(not ok),
                                withheld_delivery=0, delegation_calls=cnt['delegation_calls'], initial_check_calls=0,
                                final_gate_calls=0, checker_calls=0, repair_attempts=0, repair_successes=0,
                                core_model_calls=cnt['core_model_calls']))
            c_ws, c_art, c_ok = arts['C']
            for arm in 'DE':
                ev = wf.check_layer(arm, c_ws, risk_review=(arm == 'E' and unit in risky))
                if ev['terminal'] == 'deliver':
                    ok, _ = evaluate(t, ev['artifact']); term = STATUS[ok]
                else:
                    ok, term = None, STATUS[None]
                flag = ev.get('checker_flag')
                conf = '' if flag is None else {(1, 1): 'TP', (1, 0): 'FP', (0, 0): 'TN', (0, 1): 'FN'}[(flag, int(not c_ok))]
                checker_calls = ev['initial_check_calls'] + ev['final_gate_calls'] + ev['repair_attempts']
                sd2.append(dict(workflow_id=f'{unit}-{arm}', paired_unit_id=unit, arm=arm, strategy=STRATEGY[arm], task_id=t,
                                dataset=task.dataset, replicate=rep, candidate_id=cand['candidate_id'],
                                initial_status=STATUS[c_ok], terminal_status=term, correct_delivery=int(ok is True),
                                wrong_delivery=int(ok is False), withheld_delivery=int(ok is None),
                                delegation_calls=2 + ev['delegation_calls'], initial_check_calls=ev['initial_check_calls'],
                                final_gate_calls=ev['final_gate_calls'], checker_calls=checker_calls,
                                repair_attempts=ev['repair_attempts'], repair_successes=ev['repair_successes'],
                                core_model_calls=next(r['core_model_calls'] for r in sd2 if r['workflow_id'] == f'{unit}-C')))
                sd3.append(dict(workflow_id=f'{unit}-{arm}', paired_unit_id=unit, arm=arm, task_id=t, replicate=rep,
                                initial_status=STATUS[c_ok], initial_check_performed=ev['initial_check_performed'],
                                checker_flag=flag, error_present=int(not c_ok), confusion_class=conf,
                                repair_attempts=ev['repair_attempts'], repair_successes=ev['repair_successes'],
                                repair_unresolved=ev['repair_attempts'] - ev['repair_successes'],
                                final_gate_performed=ev['final_gate_calls'], final_gate_decision=ev['gate'] or '暂缓',
                                terminal_status=term))
    SD2 = pd.DataFrame(sd2)
    led = pd.DataFrame(pool.ledger.rows)
    led['scope'] = led.scope.where(led.scope != 'shared', '共享')
    # D and E inherit arm C's execution in the same unit, so C's execution requests are part of their workflows
    inherited = led[(led.scope == 'C')].copy()
    led = pd.concat([led] + [inherited.assign(scope=a, arm=a, workflow_id=inherited.workflow_id.str[:-1] + a) for a in 'DE'],
                    ignore_index=True)
    SD2['api_calls'] = SD2.workflow_id.map(led[led.scope != '共享'].groupby('workflow_id').size()).fillna(0).astype(int)
    SD4 = led.groupby(['scope', 'phase', 'model_key']).agg(calls=('model_id', 'size'), input_tokens=('prompt_tokens', 'sum'),
                                                           output_tokens=('completion_tokens', 'sum'), cost_usd=('cost_usd', 'sum')).reset_index()
    SD4['model'] = SD4.model_key.map({k: v.model_id for k, v in MODELS.items()})
    SD4['provider'] = SD4.model_key.map({k: v.provider for k, v in MODELS.items()})
    SD4['mean_input_tokens_per_call'] = SD4.input_tokens / SD4.calls
    SD4['mean_output_tokens_per_call'] = SD4.output_tokens / SD4.calls
    SD4['input_price_usd_per_1m'] = SD4.model_key.map({k: v.input_usd_per_1m for k, v in MODELS.items()})
    SD4['output_price_usd_per_1m'] = SD4.model_key.map({k: v.output_usd_per_1m for k, v in MODELS.items()})
    SD4 = SD4[['scope', 'phase', 'model', 'provider', 'calls', 'input_tokens', 'output_tokens', 'mean_input_tokens_per_call',
               'mean_output_tokens_per_call', 'input_price_usd_per_1m', 'output_price_usd_per_1m', 'cost_usd']]
    out.mkdir(parents=True, exist_ok=True)
    SD2.to_csv(out / 'SD2_workflow_outcomes.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(sd3).to_csv(out / 'SD3_check_repair_events.csv', index=False, encoding='utf-8-sig')
    SD4.to_csv(out / 'SD4_tokens_and_cost_by_phase.csv', index=False, encoding='utf-8-sig')
    return SD2, pd.DataFrame(sd3), SD4
