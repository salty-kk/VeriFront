"""Task- and repository-held-out RMSE of the stage, additive and decision-time models and the two comparators
(Fig. 3b, Supplementary Fig. S4a, Table S4), checked against plotting/FigS4.csv panel a. Requires raw_sources/core_count_reanalysis_2026_11_06/arm_counts.csv."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import SRC, OUT_TAB
import core

A, obs = core.A, core.observed(core.A)
rows = []
for lab, fn in [('Stage', lambda g: core.loto(A, 'stage', g)), ('Additive', lambda g: core.loto(A, 'additive', g)),
                ('Decision-time', lambda g: core.loto(A, 'pos', g)), ('Zero effect', lambda g: core.loto_simple(A, 'zero', g)),
                ('Substitute mean', lambda g: core.loto_simple(A, 'armmean', g))]:
    for g, ser in (('task', 'task held out'), ('repo', 'repository held out')):
        rows.append(dict(label=lab, series=ser, rmse=100 * core.tb_rmse(fn(g), obs)))
R = pd.DataFrame(rows)
ref = pd.read_csv(SRC / 'FigS4.csv', encoding='utf-8-sig').query("panel == 'a'")[['label', 'series', 'value']]
R = R.merge(ref, on=['label', 'series'], how='left')
R['status'] = np.where(np.isclose(R.rmse.round(2), R.value), 'match', 'MISMATCH')
R.to_csv(OUT_TAB / 'heldout_rmse.csv', index=False)
print(R.round(3).to_string(index=False))
p = core.loto(A, 'stage').merge(obs, on=['task', 'key', 'model'])
print('Pearson r, stage task-held-out predictions vs observed:', round(np.corrcoef(p.val_x, p.val_y)[0, 1], 3))
sys.exit(0 if (R.status == 'match').all() else 1)
