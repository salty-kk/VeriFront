"""Arms A-E of the prospective experiment (Methods: prospective end-to-end experiment).

A  GPT-5.5 alone.
B  shared Mini candidates; one combined data-and-method role delegated to Mini; GPT-5.5 completes.
C  shared Mini candidates; data role (Mini) and method role (DeepSeek-V3.2) delegated; GPT-5.5 completes.
D  arm C's artifact -> Mini checker against the acceptance conditions; flagged -> one repair with the findings
   (or withheld); passed -> final structural gate; anything still flagged or failing the gate is withheld.
E  as D, plus a DeepSeek-V3.2 risk-review delegate in selected units (24 of 96) whose notes go to the checker.
Every model request is recorded in the ledger with arm and phase, which yields Supplementary Data 2-4.
"""
from __future__ import annotations
import json, re, shutil
from pathlib import Path
from ..agent.actions import parse
from ..agent.loop import Trajectory, Step, SYSTEM, run_agent, prepare_workspace
from ..agent.sandbox import run_program
from ..config import RunConfig
from .evaluator import read_artifact, structural_ok, evaluate
from .tasks import E2ETask, RESULT

PH = dict(cand='候选生成', select='候选筛选', core='核心执行', single='单次委派', data='数据专员委派',
          method='方法专员委派', risk='风险复核委派', check='初检', gate='终验', repair='反馈修复')
STATUS = {True: '正确', False: '错误', None: '暂缓'}

CAND = ("Propose two analysis routes for this task as JSON: {\"primary\": <specification>, \"alternative\": "
        "<specification>}, each listing the sample rule, variable construction, estimator and standard-error type.")
SELECT = "Given these two routes, select the one that best satisfies the acceptance conditions. Reply with JSON {\"choice\": \"primary\"|\"alternative\", \"route\": <the selected specification>}."
ROLE = {
    'single': "You act as the data-and-method delegate: check the input structure, missing values, coding and sample range, then carry out the main analysis and write the result file.",
    'data': "You act as the data delegate: check input structure, missing values, variable coding and sample range, and save a cleaned analysis file for the method delegate. Do not estimate the model.",
    'method': "You act as the method delegate: carry out the main analysis, robustness checks and interpretation, and write the result file.",
}
CHECK = ("You are a checker. Compare the delivered artifact and the code that produced it with the task's acceptance "
         "conditions. Reply with JSON {\"flag\": true|false, \"findings\": [<specific problems>]}; flag only real violations.")
GATE = "Final structural gate. Confirm the artifact has every required field with a numeric value and a consistent sample size. Reply PASS or FAIL."
RISK = "List the assumptions in this analysis most likely to make the final acceptance check fail, most likely first."


def _json(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


class Workflow:
    def __init__(self, task: E2ETask, unit: str, pool, cfg: RunConfig, workdir: Path):
        self.task, self.unit, self.pool, self.cfg, self.workdir = task, unit, pool, cfg, workdir

    def _ctx(self, arm, phase, scope=None):
        return dict(scope=scope or arm, workflow_id=f'{self.unit}-{arm}', arm=arm, phase=PH[phase])

    def _ws(self, arm):
        ws = self.workdir / self.unit / arm
        prepare_workspace(ws, {self.task.input_file.name: self.task.input_file})
        return ws

    # ---------------------------------------------------------------- shared candidates (B-E)
    def candidates(self) -> dict:
        msg = [dict(role='user', content=self.task.spec() + '\n\n' + CAND)]
        r1 = self.pool('Mini', msg, **self._ctx('shared', 'cand', '共享'))
        r2 = self.pool('Mini', [dict(role='user', content=self.task.spec() + '\n\nRoutes:\n' + r1.text + '\n\n' + SELECT)],
                       **self._ctx('shared', 'select', '共享'))
        sel = _json(r2.text) or {}
        return dict(candidate_id=f'{self.unit}-C1', routes=r1.text, selected=sel.get('route', r1.text))

    # ---------------------------------------------------------------- execution with delegated roles
    def _delegate_step(self, traj, ws, j, model, role, arm, phase):
        traj_msgs = traj.messages() + [dict(role='user', content=ROLE[role])]
        r = self.pool(model, traj_msgs, max_tokens=self.cfg.max_output_tokens, **self._ctx(arm, phase))
        a = parse(r.text)
        if a.kind == 'code':
            o = run_program(a.code, ws, j, self.cfg.python, self.cfg.exec_timeout_s)
            obs, st = o.render(self.cfg.observation_chars), o.status
        else:
            obs, st = (a.text if a.kind == 'format_error' else 'Delegate ended without code.'), a.kind
        traj.steps.append(Step(j, model, ROLE[role] + '\n' + r.text, 'code' if a.kind == 'code' else 'note', a.code, obs, st,
                               r.prompt_tokens, r.completion_tokens))

    def execute(self, arm: str, cand: dict | None) -> tuple[Path, dict]:
        ws = self._ws(arm)
        user = self.task.spec() + (f"\n\nSelected analysis route:\n{json.dumps(cand['selected'], ensure_ascii=False)}" if cand else '')
        traj = Trajectory(self.task.task_id, f'{self.unit}-{arm}', SYSTEM, user)
        roles = {'A': [], 'B': [('Mini', 'single', 'single')], 'C': [('Mini', 'data', 'data'), ('DS', 'method', 'method')]}[arm]
        for j, (model, role, phase) in enumerate(roles, start=1):
            self._delegate_step(traj, ws, j, model, role, arm, phase)
        run_agent(traj, ws, self.pool, lambda j: 'F', self.cfg, start=len(roles) + 1, ctx=self._ctx(arm, 'core'))
        traj.save(ws / 'trajectory.json')
        counts = dict(core_model_calls=sum(s.model == 'F' for s in traj.steps), delegation_calls=len(roles))
        return ws, counts

    # ---------------------------------------------------------------- checking layer (D, E)
    def check_layer(self, arm: str, c_ws: Path, risk_review: bool) -> dict:
        ws = self.workdir / self.unit / arm
        if ws.exists():
            shutil.rmtree(ws)
        shutil.copytree(c_ws, ws)                                   # inherit arm C's artifact
        art = read_artifact(ws)
        code = '\n\n'.join(p.read_text() for p in sorted((ws / '.actions').glob('*.py')))[-12000:]
        ev = dict(delegation_calls=0, initial_check_calls=0, final_gate_calls=0, repair_attempts=0, repair_successes=0)
        notes = ''
        if risk_review:
            r = self.pool('DS', [dict(role='user', content=self.task.spec() + '\n\nCode:\n' + code + '\n\n' + RISK)],
                          **self._ctx(arm, 'risk'))
            notes, ev['delegation_calls'] = r.text, 1
        if art is None:
            return dict(ev, initial_check_performed=0, checker_flag=None, terminal=None, gate=None, artifact=None, ws=ws)
        prompt = (self.task.spec() + '\n\nArtifact:\n' + json.dumps(art) + '\n\nCode:\n' + code +
                  (f'\n\nRisk review:\n{notes}' if notes else '') + '\n\n' + CHECK)
        r = self.pool('Mini', [dict(role='user', content=prompt)], **self._ctx(arm, 'check'))
        ev['initial_check_calls'] = 1
        verdict = _json(r.text) or {'flag': True, 'findings': ['checker output unparseable']}
        flag = bool(verdict.get('flag'))
        out = dict(ev, initial_check_performed=1, checker_flag=int(flag), gate=None, ws=ws)
        if flag:
            ev['repair_attempts'] = 1
            traj = Trajectory.load(c_ws / 'trajectory.json')
            traj.steps = [s for s in traj.steps if s.kind != 'final']
            traj.user += '\n\nChecker findings to address:\n' + '\n'.join(f'- {x}' for x in verdict.get('findings', []))
            cfg = RunConfig(**{**self.cfg.__dict__, 'max_actions': len(traj.steps) + 4})
            run_agent(traj, ws, self.pool, lambda j: 'F', cfg, start=len(traj.steps) + 1, ctx=self._ctx(arm, 'repair'))
            art = read_artifact(ws)
            r = self.pool('Mini', [dict(role='user', content=self.task.spec() + '\n\nRepaired artifact:\n' + json.dumps(art) + '\n\n' + CHECK)],
                          **self._ctx(arm, 'repair'))
            still = bool((_json(r.text) or {'flag': True}).get('flag'))
            ev['repair_successes'] = int(not still and art is not None)
            if still or art is None:
                return dict(out, **ev, terminal=None, artifact=art)
        g = self.pool('Mini', [dict(role='user', content=json.dumps(art) + '\n\n' + GATE)], **self._ctx(arm, 'gate'))
        ev['final_gate_calls'] = 1
        passed = structural_ok(art) and 'PASS' in g.text.upper() and 'FAIL' not in g.text.upper()
        return dict(out, **ev, gate='结构通过' if passed else '结构未通过', terminal=('deliver' if passed else None), artifact=art)
