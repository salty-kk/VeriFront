"""ScienceAgentBench adapter (Methods: task sources).

Task inputs come from the Hugging Face sheet `osunlp/ScienceAgentBench` (split "verified"); datasets and evaluation
programs come from the benchmark's GitHub release (https://github.com/OSU-NLP-Group/ScienceAgentBench), unpacked
locally as  <bench_dir>/datasets/<dataset folder>  and  <bench_dir>/eval_programs/<eval_script_name>.
Each evaluation program defines eval() returning (success, log), with success in {0, 1}.
"""
from __future__ import annotations
import importlib.util, json, os, subprocess, sys
from dataclasses import dataclass
from pathlib import Path

PRIMARY_TASKS = [18, 37, 40, 45, 53, 58, 60, 85, 92]
REPOSITORIES = {18: 'anikaliu/camda-dili', 37: 'mad-lab-fau/biopsykit', 40: 'anikaliu/camda-dili',
                45: 'mad-lab-fau/biopsykit', 53: 'rasterio/rasterio', 58: 'nriesterer/syllogistic-nvc',
                60: 'nriesterer/syllogistic-nvc', 85: 'mad-lab-fau/biopsykit', 92: 'brand-d/cogsci-jnmf'}  # from arm_counts.csv


@dataclass
class SABTask:
    instance_id: int
    task_inst: str
    domain_knowledge: str
    dataset_folder_tree: str
    dataset_preview: str
    output_fname: str
    eval_script_name: str
    github_name: str

    def user_message(self, use_knowledge: bool = True) -> str:
        parts = [self.task_inst]
        if use_knowledge and self.domain_knowledge:
            parts.append('Domain knowledge:\n' + self.domain_knowledge)
        parts += ['Dataset directory structure:\n' + self.dataset_folder_tree, 'Dataset preview:\n' + self.dataset_preview,
                  f'Write all outputs under pred_results/; the primary output is {self.output_fname}.']
        return '\n\n'.join(parts)

    def dataset_folder(self) -> str:
        # first line of the folder tree is the dataset folder, e.g. "|-- clintox/"
        first = self.dataset_folder_tree.strip().splitlines()[0]
        return first.strip('|-` /')


def load_tasks(ids=PRIMARY_TASKS, cache: Path | None = None) -> dict[int, SABTask]:
    if cache and cache.exists():
        rows = json.loads(cache.read_text())
    else:
        from datasets import load_dataset   # pip install datasets
        rows = [dict(r) for r in load_dataset('osunlp/ScienceAgentBench', split='verified')]
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(rows))
    fields = SABTask.__dataclass_fields__
    return {int(r['instance_id']): SABTask(**{k: (r.get(k) or '') if k != 'instance_id' else int(r[k]) for k in fields})
            for r in rows if int(r['instance_id']) in set(ids)}


def task_inputs(task: SABTask, bench_dir: Path) -> dict:
    folder = task.dataset_folder()
    return {f'benchmark/datasets/{folder}': bench_dir / 'datasets' / folder}


def evaluate(task: SABTask, workspace: Path, bench_dir: Path, python: str = 'python3', timeout_s: int = 900) -> tuple[int, str]:
    """Run the task's evaluation program inside the branch workspace; returns (success, log)."""
    src = bench_dir / 'eval_programs' / task.eval_script_name
    runner = ("import importlib.util,json,sys\n"
              f"s=importlib.util.spec_from_file_location('ev',{str(src)!r});m=importlib.util.module_from_spec(s);s.loader.exec_module(m)\n"
              "r=m.eval();print(json.dumps({'success':int(r[0]),'log':str(r[1])[:2000]}))\n")
    if not (workspace / task.output_fname).exists():
        return 0, f'missing output {task.output_fname}'
    try:
        p = subprocess.run([python, '-c', runner], cwd=workspace, capture_output=True, text=True, timeout=timeout_s)
        out = json.loads(p.stdout.strip().splitlines()[-1])
        return out['success'], out['log']
    except Exception as e:                      # evaluator crash counts as failure, with the reason kept
        return 0, f'evaluator error: {e}'
