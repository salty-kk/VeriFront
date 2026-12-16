"""Offline tests: checks, agent loop, state reconstruction, end-to-end arms A-E (scripted models)."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from verifront.config import MODELS, RunConfig
from verifront.llm import ScriptedClient, ModelPool, Ledger
from verifront.agent.loop import Trajectory, SYSTEM, run_agent, prepare_workspace
from verifront.agent.state import reconstruct, prefix_compatible
from verifront.e2e import run as e2e_run
from verifront.e2e.evaluator import read_artifact, evaluate
from verifront.e2e.tasks import load_tasks
from scripted import responder, GOOD_NT07, BAD_NT07


def pool_for(state):
    f = responder(state)
    return ModelPool({k: ScriptedClient(s, f) for k, s in MODELS.items()}, Ledger())


def test_agent_and_reconstruction():
    t = load_tasks()['NT07']
    with tempfile.TemporaryDirectory() as d:
        ws = Path(d) / 'ws'; prepare_workspace(ws, {t.input_file.name: t.input_file})
        tr = run_agent(Trajectory('NT07', 'p1', SYSTEM, t.spec()), ws, pool_for({}), lambda j: 'F', RunConfig())
        assert tr.finished and evaluate('NT07', read_artifact(ws))[0]
        st = reconstruct(tr, 2, Path(d) / 'ws2', {t.input_file.name: t.input_file}, RunConfig(), 'k', 'F')
        assert prefix_compatible(tr, st) and (Path(d) / 'ws2' / 'pred_results/result.json').exists()


def test_wrong_artifact_is_wrong():
    t = load_tasks()['NT07']
    with tempfile.TemporaryDirectory() as d:
        ws = Path(d); prepare_workspace(ws, {t.input_file.name: t.input_file})
        run_agent(Trajectory('NT07', 'p', SYSTEM, t.spec()), ws, pool_for({'code': BAD_NT07}), lambda j: 'F', RunConfig())
        ok, det = evaluate('NT07', read_artifact(ws))
        assert not ok and det['se'] is False and det['primary'] is True


def test_e2e_arms(flag_first=False):
    with tempfile.TemporaryDirectory() as d:
        SD2, SD3, SD4 = e2e_run.run(pool_for({'flag_first': flag_first}), Path(d), ['NT07'], replicates=2, n_risk=1)
        assert len(SD2) == 10 and set(SD2.arm) == set('ABCDE')
        assert (SD2.terminal_status == '正确').all(), SD2[['arm', 'terminal_status']]
        assert {'共享', 'A', 'B', 'C', 'D', 'E'} <= set(SD4.scope)
        return SD2, SD3, SD4


def test_e2e_repair_path():
    SD2, SD3, SD4 = test_e2e_arms(flag_first=True)
    assert SD3.repair_attempts.sum() == 1 and SD3.repair_successes.sum() == 1 and (SD3.confusion_class == 'FP').sum() == 1




def test_review_panel():
    import json, numpy as np
    from verifront.review.tasks.nsw import NSW
    from verifront.review.panel import generate_candidate, review
    from verifront.analysis.review_stats import decomposition, gamma_by_task
    rng = np.random.default_rng(0)
    mk = lambda n, t: pd.DataFrame(dict(treat=t, age=rng.integers(17, 55, n), nodegree=rng.integers(0, 2, n),
                                        re74=rng.gamma(1, 3000, n), re75=rng.gamma(1, 3000, n), re78=rng.gamma(1, 5000, n)))
    task = NSW(pd.concat([mk(185, 1), mk(260, 0)]), mk(500, 0), mk(800, 0))
    good, bad = {'strata_earnings': 'pre', 'benchmark_population': 'full'}, {'strata_earnings': 'post', 'benchmark_population': 'overlap'}

    def resp(model):
        def f(m):
            last = m[-1]['content']
            if 'Candidate:' not in last:
                return '```json\n' + json.dumps(bad if model == 'Mini' else good) + '\n```'
            return '```json\n' + json.dumps(good if ('Findings' in last or '"pre"' in last) else bad) + '\n```'
        return f
    pool = ModelPool({k: ScriptedClient(s, resp(k)) for k, s in MODELS.items()}, Ledger())
    rows = []
    for g in ('F', 'Mini'):
        c = generate_candidate(task, pool, g, {})
        for cond in ('ordinary', 'placebo', 'diagnostic'):
            r = review(task, c, cond, pool, {})
            rows.append(dict(task='nsw', generator=g, condition=r['condition'], initial_status=r['initial_status'], Y=r['Y']))
    R = pd.DataFrame(rows)
    assert R.query("generator == 'Mini' and condition == 'diagnostic'").Y.iloc[0] == 1
    assert R.query("generator == 'Mini' and condition == 'ordinary'").Y.iloc[0] == 0
    assert gamma_by_task(R[R.condition != 'placebo']).iloc[0] == 1


def test_reference_estimates_match_sd6():
    import numpy as np
    from verifront.config import ADDITIONAL_DATA
    from verifront.e2e.reference import TASKS

    sd6 = pd.read_csv(ADDITIONAL_DATA / 'SD6_reference_estimates.csv', encoding='utf-8-sig').set_index('task_id')
    assert set(TASKS) == set(sd6.index)
    for task_id, estimator in TASKS.items():
        got = estimator()
        target = sd6.loc[task_id]
        pairs = (
            (got['n'], target['使用样本数']),
            (got['est'], target['主指标值']),
            (got['se'], target['标准误']),
            (got['aux'], target['辅助指标值']),
            (got['fit'], target['拟合指标值']),
        )
        for actual, expected in pairs:
            if pd.isna(expected):
                assert pd.isna(actual), f'{task_id}: expected NaN, got {actual}'
            else:
                assert np.isclose(actual, expected, rtol=1e-6, atol=1e-9), (
                    f'{task_id}: expected {expected}, got {actual}'
                )



if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('passed', name)
