"""Held-out task specifications NT01-NT12 (Supplementary Data 1) and the delivered-artifact schema."""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
from ..config import ADDITIONAL_DATA

SD1 = ADDITIONAL_DATA / 'SD1_task_definitions.csv'
RESULT = 'pred_results/result.json'
SCHEMA = {'n': 'number of observations used', 'primary': 'value of the primary quantity',
          'se': 'standard error of the primary quantity (null if not applicable)',
          'aux': 'value of the auxiliary quantity', 'fit': 'value of the fit statistic'}


@dataclass
class E2ETask:
    task_id: str
    dataset: str
    input_file: Path
    sha256: str
    target: str
    objective: str
    method: str
    acceptance: str
    primary_name: str
    aux_name: str
    fit_name: str

    def spec(self) -> str:
        fields = '\n'.join(f'  "{k}": {v}' for k, v in SCHEMA.items())
        return (f"Task {self.task_id} ({self.dataset}).\nInput file: {self.input_file.name} (SHA-256 {self.sha256}).\n"
                f"Target variable: {self.target}\nScientific objective: {self.objective}\nRequired analysis: {self.method}\n"
                f"Acceptance conditions: {self.acceptance}\nPrimary quantity: {self.primary_name}; auxiliary quantity: "
                f"{self.aux_name}; fit statistic: {self.fit_name}.\n"
                f"Deliver {RESULT} as a JSON object with fields:\n{fields}")

    def check_input(self) -> bool:
        return hashlib.sha256(self.input_file.read_bytes()).hexdigest() == self.sha256


def load_tasks() -> dict[str, E2ETask]:
    d = pd.read_csv(SD1, encoding='utf-8-sig')
    ref = pd.read_csv(ADDITIONAL_DATA / 'SD6_reference_estimates.csv', encoding='utf-8-sig').set_index('task_id')
    out = {}
    for _, r in d.iterrows():
        out[r.task_id] = E2ETask(r.task_id, r['数据集'], ADDITIONAL_DATA / r['输入文件'], r.SHA256, r['目标变量'],
                                 r['任务目标'], r['主要方法'], r['验收条件'], ref.loc[r.task_id, '主指标'],
                                 ref.loc[r.task_id, '辅助指标'], ref.loc[r.task_id, '拟合指标'])
    return out
