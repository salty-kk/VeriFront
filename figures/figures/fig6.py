"""Fig. 6 - retrospective allocation and prospective validation of delegation with checking and repair.

Inputs: figures/data/Fig6_retrospective_allocation.csv (retrospective panels a, b; values from the retrospective
allocation analysis, whose code is not part of this package - see README) and raw_sources/Additional/SD2-SD4 (prospective
experiment, panels c-i). Outputs: outputs/figures/Fig6.pdf/.png and outputs/source_data/Fig6.csv. Style: white
background, closed frame, inward ticks, Arial (Liberation Sans is used as the metric-identical fallback where Arial
is not installed); no gradients, shadows or 3D effects.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.ticker import AutoMinorLocator
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
import sys
sys.path.insert(0, str(HERE.parent))
from paths import SD, OUT_FIG as OUT, OUT_SRC as SRC

MM = 1 / 25.4
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 6.5, 'axes.labelsize': 6.5, 'axes.titlesize': 6.5,
    'xtick.labelsize': 6.0, 'ytick.labelsize': 6.0, 'legend.fontsize': 5.8,
    'axes.linewidth': 0.7, 'axes.edgecolor': '#000000', 'axes.facecolor': 'white', 'figure.facecolor': 'white',
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'xtick.minor.size': 1.4, 'ytick.minor.size': 1.4,
    'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
    'xtick.major.pad': 2.2, 'ytick.major.pad': 2.2, 'axes.labelpad': 2.2,
    'legend.frameon': False, 'legend.handlelength': 1.6, 'legend.handletextpad': 0.4, 'legend.labelspacing': 0.3,
    'pdf.fonttype': 42, 'mathtext.default': 'regular', 'svg.fonttype': 'none', 'axes.unicode_minus': True, 'lines.linewidth': 1.0,
})

INK = '#1A1A1A'
C_OK, C_HELD, C_WRONG = '#4E8A5A', '#A6A6A6', '#B4463C'
POL = {  # retrospective allocation rules (hues as in Figs 2-3)
    'Frontier': ('#000000', 'o'), 'Always Mini': ('#B4463C', 's'), 'Always DeepSeek': ('#2F5F8F', 'o'),
    'Static rule': ('#8C8C8C', 'v'), 'Stage router': ('#404040', 'o'), 'Additive router': ('#B8892B', 's'),
    'Interaction router': ('#76609A', '^'), 'Joint router': ('#3C8C8C', 'D'),
}
ARMS = list('ABCDE')
ANAME = {'A': 'Frontier only', 'B': 'Single delegation', 'C': 'Multi-role delegation',
         'D': 'C + checking', 'E': 'D + risk review'}


def mm_axes(fig, x, y, w, h):
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def frame(ax, minor_x=True, minor_y=True):
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.7)
    ax.tick_params(which='both', top=False, right=False)
    if minor_x and ax.get_xscale() == 'linear':
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if minor_y and ax.get_yscale() == 'linear':
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def ref(ax, v, axis='y'):
    (ax.axhline if axis == 'y' else ax.axvline)(v, color='#8C8C8C', lw=0.6, ls=(0, (3, 2)), zorder=0)


def letter(fig, x, y, s):
    W, H = fig.get_size_inches() / MM
    fig.text(x / W, 1 - y / H, s, fontsize=9, fontweight='bold', va='top', ha='left')


def mn(v, fmt='{:+.1f}'):
    return fmt.format(v).replace('-', '\u2212')


class Source:
    def __init__(self):
        self.rows = []

    def add(self, panel, label, value, series='', x=np.nan, lower=np.nan, upper=np.nan, n=np.nan, unit='',
            status='computed', note=''):
        self.rows.append(dict(figure='Fig6', panel=panel, label=label, series=series, x=x, value=value,
                              lower=lower, upper=upper, n=n, unit=unit, status=status, note=note))

    def save(self, path):
        pd.DataFrame(self.rows).to_csv(path, index=False, encoding='utf-8-sig')


# ------------------------------------------------------------------ data
retro = pd.read_csv(HERE / 'data' / 'Fig6_retrospective_allocation.csv', encoding='utf-8-sig')
w = pd.read_csv(SD / 'SD2_workflow_outcomes.csv', encoding='utf-8-sig')
chk = pd.read_csv(SD / 'SD3_check_repair_events.csv', encoding='utf-8-sig')
cost = pd.read_csv(SD / 'SD4_tokens_and_cost_by_phase.csv', encoding='utf-8-sig')
w['out'] = w.terminal_status.map({'正确': 'Correct', '暂缓': 'Withheld', '错误': 'Wrong'})
w['ok'], w['wrong'], w['held'] = w.correct_delivery, w.wrong_delivery, w.withheld_delivery
cost['cpc'] = cost.cost_usd / cost.calls


def cpc(arm, phase):
    r = cost[(cost.scope == arm) & (cost.phase == phase)]
    return float(r.cpc.iloc[0]) if len(r) else 0.0


SHARED_TOTAL = cost[cost.scope == '共享'].cost_usd.sum()
SHARED = SHARED_TOTAL / 96 / 4  # candidate generation and screening, split equally over arms B-E


def wf_cost(r):
    a = r.arm
    c = r.core_model_calls * cpc(a, '核心执行')
    if a == 'B':
        c += r.delegation_calls * cpc('B', '单次委派')
    if a in 'CDE':
        c += cpc(a, '数据专员委派') + cpc(a, '方法专员委派')
        if a == 'E' and r.delegation_calls == 3:
            c += cpc('E', '风险复核委派')
    if a in 'DE':
        c += r.initial_check_calls * cpc(a, '初检') + r.final_gate_calls * cpc(a, '终验') + r.repair_attempts * cpc(a, '反馈修复')
    if a != 'A':
        c += SHARED
    return c


w['cost'] = w.apply(wf_cost, axis=1)
tot_phase = cost.groupby('scope').cost_usd.sum()
for a in ARMS:  # per-workflow allocation reproduces the phase totals of Supplementary Data 4
    assert abs(w[w.arm == a].cost.sum() - (tot_phase[a] + (0 if a == 'A' else SHARED_TOTAL / 4))) < 1e-6, a

# task-cluster bootstrap: 10,000 draws, seed as in analysis/e2e.py
METRICS = ['ok', 'wrong', 'held', 'cost', 'api_calls', 'core_model_calls']
tasks = sorted(w.task_id.unique())
SUM = {m: w.pivot_table(index='task_id', columns='arm', values=m, aggfunc='sum').loc[tasks, ARMS].to_numpy() for m in METRICS}
NUM = w.pivot_table(index='task_id', columns='arm', values='ok', aggfunc='size').loc[tasks, ARMS].to_numpy()
rng = np.random.default_rng(20261214)
CNT = np.stack([np.bincount(rng.choice(len(tasks), len(tasks), replace=True), minlength=len(tasks)) for _ in range(10000)])
BOOT = {m: (CNT @ SUM[m]) / (CNT @ NUM) for m in METRICS}
POINT = {m: w.groupby('arm')[m].mean().loc[ARMS].to_numpy() for m in METRICS}
AI = {a: i for i, a in enumerate(ARMS)}


def contrast(m, a, b):
    return POINT[m][AI[a]] - POINT[m][AI[b]], BOOT[m][:, AI[a]] - BOOT[m][:, AI[b]]


S6 = Source()
FW, FH = 180, 166
fig = plt.figure(figsize=(FW * MM, FH * MM))
R1, R2, R3, H = 9, 65, 121, 37   # row tops and axes height (mm)
X0 = 12                           # common left edge of the first column
L1, L2, L3 = 1, 85, 140           # panel-letter columns (mm)

# ================================================================== a  Pareto trade-off paths (retrospective)
ax = mm_axes(fig, X0, R1, 46, H)
a_ = retro[retro.panel == 'a']
ref(ax, a_[a_.label == 'Frontier'].value.iloc[0])
pts = []
for lab in ['Frontier', 'Always Mini', 'Always DeepSeek', 'Static rule']:
    r = a_[a_.label == lab].iloc[0]; c, mk = POL[lab]
    ax.errorbar(r.x, r.value, yerr=[[r.value - r.lower], [r.upper - r.value]], fmt=mk, color=c, mfc='white', mec=c,
                ms=4.0, mew=0.9, elinewidth=0.7, capsize=1.6, capthick=0.7, zorder=3)
    pts.append((r.x, r.value))
    S6.add('a', lab, r.value, x=r.x, lower=r.lower, upper=r.upper, n=9, unit='% task-balanced success',
           note='x = % reduction in recorded frontier calls; 22 primary states; interval = central 95% task bootstrap')
for lab in ['Stage router', 'Additive router', 'Interaction router', 'Joint router']:
    g = a_[a_.label == lab].copy(); c, mk = POL[lab]
    g['th'] = g.series.str.extract(r'([\d.]+)').astype(float); g = g.sort_values('th')
    ax.plot(g.x, g.value, '-', color=c, lw=0.9, zorder=2)
    ax.plot(g.x.iloc[1:], g.value.iloc[1:], mk, color=c, mfc='white', mec=c, ms=2.8, mew=0.7, zorder=3)
    r = g.iloc[0]
    ax.errorbar(r.x, r.value, yerr=[[r.value - r.lower], [r.upper - r.value]], fmt=mk, color=c, mec=c, ms=4.0,
                elinewidth=0.7, capsize=1.6, capthick=0.7, zorder=4)
    for _, q in g.iterrows():
        pts.append((q.x, q.value))
        S6.add('a', lab, q.value, series=q.series, x=q.x, lower=q.lower, upper=q.upper, n=9, unit='% task-balanced success',
               note='filled marker = allowed predicted loss 0; open markers = 5, 10 and 20 pp')
P = np.array(pts); P = P[np.argsort(-P[:, 0])]
front, best = [], -np.inf
for x, y in P:  # non-dominated set (higher call reduction, higher success)
    if y > best + 1e-9:
        front.append((x, y)); best = y
front = np.array(sorted(front))
ax.plot(front[:, 0], front[:, 1], color='#000000', lw=0.7, ls=(0, (1, 1.2)), zorder=1)
for x, y in front:
    S6.add('a', 'Pareto front', y, x=x, unit='% task-balanced success', note='non-dominated allocation rules')
ax.set_xlim(-2, 34); ax.set_ylim(54, 100); ax.set_xticks([0, 10, 20, 30]); ax.set_yticks([60, 70, 80, 90, 100])
frame(ax); ax.set_xlabel('Frontier-call reduction (%)'); ax.set_ylabel('Task-balanced success (%)')
hs = []
for lab in POL:
    c, mk = POL[lab]; rt = 'router' in lab
    hs.append(plt.Line2D([], [], color=c, marker=mk, ls='-' if rt else 'none', lw=0.9, ms=3.6,
                         mfc=c if rt else 'white', mec=c, mew=0.9, label=lab))
hs.append(plt.Line2D([], [], color='#000000', ls=(0, (1, 1.2)), lw=0.7, label='Pareto front'))
ax.legend(handles=hs, loc='upper left', bbox_to_anchor=(1.03, 1.0), borderaxespad=0, handlelength=1.5)
letter(fig, L1, R1 - 6, 'a')

# ================================================================== b  slope chart: saving at delegation vs after continuation
ax = mm_axes(fig, 97, R1, 18, H)
b_ = retro[retro.panel == 'b']
ylab = {'Always Mini': 1.05, 'Static rule': 0.625, 'Joint router': 0.48, 'Stage router': 0.27, 'Always DeepSeek': 0.165}
for p in ylab:
    d0, cont, dn = (b_[(b_.label == p) & (b_.series == s_)].value.iloc[0] for s_ in ('Delegated', 'Continuation', 'Net saved'))
    c, mk = POL[p]; filled = 'router' in p
    ax.plot([0, 1], [d0, dn], '-', color=c, lw=1.0, zorder=2)
    ax.plot([0, 1], [d0, dn], mk, color=c, mfc=c if filled else 'white', mec=c, ms=3.8, mew=0.9, zorder=3)
    ax.text(1.36, ylab[p], f'{p.replace("Always ", "").replace(" router", "")}', va='center', ha='left', fontsize=5.6, color=c)
    ax.text(2.95, ylab[p], mn(100 * cont / d0, "{:+.0f}%"), va='center', ha='right', fontsize=5.6, color=c)
    for s_, v in (('Delegated', d0), ('Continuation', cont), ('Net saved', dn)):
        S6.add('b', p, v, series=s_, unit='frontier calls per state',
               note='allowed predicted loss 0; Continuation = change in continuation frontier calls (negative = additional calls)')
ax.set_xlim(-0.3, 1.3); ax.set_ylim(0, 1.2); ax.set_yticks([0, 0.4, 0.8, 1.2])
ax.set_xticks([0, 1], ['Immediate', 'Net'])
frame(ax, minor_x=False); ax.tick_params(axis='x', length=0)
ax.set_ylabel('Frontier calls saved per state')
ax.text(2.95, 1.2, 'Change by\ncontinuation', fontsize=5.2, ha='right', va='bottom', color='#555555', linespacing=1.0)
letter(fig, L2, R1 - 6, 'b')

# ================================================================== c  design matrix of the prospective experiment
ax = mm_axes(fig, 157.5, R1 + 11, 22, H - 13)
cols = ['Frontier steps', 'Delegated roles', 'Check + repair', 'Final gate', 'Risk review']
M = {'A': ['all', '0', '', '', ''], 'B': ['rest', '1', '', '', ''], 'C': ['rest', '2', '', '', ''],
     'D': ['rest', '2', '●', '●', ''], 'E': ['rest', '2', '●', '●', '●']}
for i, arm in enumerate(ARMS):
    for j, v in enumerate(M[arm]):
        ax.add_patch(Rectangle((j, i), 1, 1, fc='#E6ECF3' if v not in ('', '0') else 'white', ec='#7F7F7F', lw=0.5))
        if v == '●':
            ax.plot(j + 0.5, i + 0.5, 'o', ms=3.0, color=INK)
        else:
            ax.text(j + 0.5, i + 0.52, v if v else '–', ha='center', va='center', fontsize=5.0 if len(v) > 2 else 6.0,
                    color=INK if v else '#A0A0A0')
ax.set_xlim(0, 5); ax.set_ylim(5, 0)
ax.set_xticks(np.arange(5) + 0.5, cols, fontsize=5.2, rotation=90); ax.xaxis.tick_top()
ax.set_yticks(np.arange(5) + 0.5, [f'{a}  {ANAME[a]}' for a in ARMS], fontsize=5.4)
ax.tick_params(length=0, pad=1.5)
for s in ax.spines.values():
    s.set_visible(False)
ax.text(5.0, 5.35, 'Risk review in 24 of 96 units\n12 held-out tasks × 8 replicates', ha='right', va='top', fontsize=5.3,
        linespacing=1.15)
letter(fig, L3, R1 - 6, 'c')

# ================================================================== d  alluvial plot: arm A -> arm C -> arm E
ax = mm_axes(fig, X0, R2, 66, H)
piv = w.pivot(index='paired_unit_id', columns='arm', values='out')
CATS = ['Correct', 'Withheld', 'Wrong']; CCOL = {'Correct': C_OK, 'Withheld': C_HELD, 'Wrong': C_WRONG}
STAGES, XS, NW, GAP = ['A', 'C', 'E'], [0, 1, 2], 0.13, 5.0
pos = {}
for s, x in zip(STAGES, XS):
    y = 0
    for k in CATS:
        n = int((piv[s] == k).sum())
        pos[(s, k)] = [y, y + n, y, y]  # bottom, top, outgoing cursor, incoming cursor
        ax.add_patch(Rectangle((x - NW / 2, y), NW, n, fc=CCOL[k], ec=INK, lw=0.4, zorder=3))
        S6.add('d', s, n, series=k, n=96, unit='paired units', status='observed', note=f'terminal status in arm {s}')
        y += n + GAP


def ribbon(x0, y0a, y0b, x1, y1a, y1b, color):
    xm = (x0 + x1) / 2
    v = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    cd = [MPath.MOVETO] + [MPath.CURVE4] * 3 + [MPath.LINETO] + [MPath.CURVE4] * 3 + [MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(v, cd), fc=color, ec='none', alpha=0.40, zorder=1))


labels_d = []
for (s0, s1), (x0, x1) in zip([('A', 'C'), ('C', 'E')], [(0, 1), (1, 2)]):
    for k0 in CATS:
        for k1 in CATS:
            n = int(((piv[s0] == k0) & (piv[s1] == k1)).sum())
            if n == 0:
                continue
            o, i_ = pos[(s0, k0)], pos[(s1, k1)]
            ribbon(x0 + NW / 2, o[2], o[2] + n, x1 - NW / 2, i_[3], i_[3] + n, CCOL[k0])
            if k0 != k1:
                labels_d.append(((x0 + x1) / 2, (o[2] + i_[3]) / 2 + n / 2, n, CCOL[k0]))
            S6.add('d', f'{s0} to {s1}', n, series=f'{k0} to {k1}', n=96, unit='paired units', status='observed')
            o[2] += n; i_[3] += n
for xm, ym, n, c in labels_d:
    ax.text(xm, ym, str(n), fontsize=5.4, ha='center', va='center', color=c, zorder=5,
            bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'))
for s, x in zip(STAGES, XS):
    for k in CATS:
        b0, b1 = pos[(s, k)][:2]
        right = s == 'E'
        ax.text(x + (NW / 2 + 0.03) * (1 if right else -1), (b0 + b1) / 2, str(int(b1 - b0)), ha='left' if right else 'right',
                va='center', fontsize=5.8, color=CCOL[k] if k != 'Withheld' else '#5A5A5A')
ax.set_xlim(-0.4, 2.4); ax.set_ylim(96 + 2 * GAP + 1, -1)
ax.set_xticks(XS, ['Arm A\nfrontier only', 'Arm C\nmulti-role delegation', 'Arm E\nwith checking'])
ax.set_yticks([]); frame(ax, minor_x=False, minor_y=False); ax.tick_params(axis='x', length=0)
ax.set_ylabel('Paired units (n = 96)')
ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=CCOL[k], ec=INK, lw=0.4, label=k) for k in CATS],
          loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.0, borderaxespad=0.25, columnspacing=1.4)
letter(fig, L1, R2 - 6, 'd')

# ================================================================== e  violins of paired differences (task-cluster bootstrap)
ax = mm_axes(fig, 97, R2, 40, H)
ref(ax, 0)
GROUPS = [('ok', 'Correct', C_OK), ('wrong', 'Wrong', C_WRONG), ('held', 'Withheld', '#6E6E6E')]
xt, xl = [], []
for gi, (m, lab, c) in enumerate(GROUPS):
    for ci, base in enumerate(['A', 'C']):
        x = gi * 2.6 + ci * 1.05
        pt, d = contrast(m, 'E', base); pt, d = 100 * pt, 100 * d
        lo, hi = np.percentile(d, [2.5, 97.5]); lo90, hi90 = np.percentile(d, [5, 95])
        grid = np.linspace(d.min() - 1.2, d.max() + 1.2, 300)
        dens = gaussian_kde(d, bw_method=0.45)(grid); dens = dens / dens.max() * 0.42
        ax.fill_betweenx(grid, x - dens, x + dens, fc=c, alpha=0.28 if base == 'A' else 0.0, ec='none', zorder=1)
        ax.plot(x - dens, grid, color=c, lw=0.6, zorder=2); ax.plot(x + dens, grid, color=c, lw=0.6, zorder=2)
        ax.errorbar(x, pt, yerr=[[pt - lo], [hi - pt]], fmt='o', ms=3.4, color=c, mfc=c if base == 'A' else 'white',
                    mec=c, mew=0.9, elinewidth=0.9, capsize=1.6, capthick=0.7, zorder=4)
        xt.append(x); xl.append(f'vs {base}')
        S6.add('e', f'E minus {base}', pt, series=lab, lower=lo, upper=hi, n=96, unit='percentage points',
               note=f'paired difference; central 95% task-cluster bootstrap (10,000 draws, 12 tasks); one-sided 95% bounds {lo90:.2f} and {hi90:.2f} pp')
    ax.text(gi * 2.6 + 0.525, 13.4, lab, ha='center', va='top', fontsize=6.2, color=c)
ax.set_xticks(xt, xl, fontsize=5.6); ax.tick_params(axis='x', length=0)
ax.set_xlim(-0.65, 2 * 2.6 + 1.05 + 0.65); ax.set_ylim(-12, 14); ax.set_yticks([-10, -5, 0, 5, 10])
frame(ax, minor_x=False)
for xv in (1.825, 4.425):
    ax.axvline(xv, color='#C8C8C8', lw=0.5, zorder=0)
ax.set_ylabel('Arm E minus reference arm (pp)')
letter(fig, L2, R2 - 6, 'e')

# ================================================================== f  paired 2x2 tables: checker decision x true status
cf = {a: chk[chk.arm == a].confusion_class.value_counts() for a in 'DE'}
for k, arm in enumerate('DE'):
    ax = mm_axes(fig, 153, R2 + 5 + k * 19.5, 13, 12.5)
    for (cx, cy), key in {(0, 0): 'TP', (1, 0): 'FP', (0, 1): 'FN', (1, 1): 'TN'}.items():
        n = int(cf[arm].get(key, 0))
        fc = {'TP': '#2F5F8F', 'TN': '#E6ECF3', 'FP': '#F3D9D6', 'FN': '#F3D9D6'}[key]
        ax.add_patch(Rectangle((cx, cy), 1, 1, fc=fc, ec=INK, lw=0.6))
        tc = 'white' if key == 'TP' else INK
        ax.text(cx + 0.5, cy + 0.47, str(n), ha='center', va='center', fontsize=6.8, color=tc)
        ax.text(cx + 0.93, cy + 0.85, key, ha='right', va='center', fontsize=4.2, color='#DDE6F0' if key == 'TP' else '#555555')
        S6.add('f', arm, n, series=key, n=86, unit='artifacts delivered by arm C', status='observed',
               note='rows = checker decision (flagged, passed); columns = true status (wrong, correct)')
    ax.set_xlim(0, 2); ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5], ['Wrong', 'Correct'], fontsize=5.3); ax.xaxis.tick_top()
    ax.set_yticks([0.5, 1.5], ['Flagged', 'Passed'], fontsize=5.3); ax.tick_params(length=0, pad=1.2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(-1.3, -0.62, f'Arm {arm}', fontsize=6.3, fontweight='bold', ha='left', va='bottom')
    g = chk[chk.arm == arm]
    att, suc = int(g.repair_attempts.sum()), int(g.repair_successes.sum())
    tp, fp = int(cf[arm].get('TP', 0)), int(cf[arm].get('FP', 0))
    ax.text(2.15, 0.5, f'repaired {suc}/{att}\nwithheld {tp - suc}', fontsize=5.3, va='center', ha='left', color=C_OK, linespacing=1.15)
    ax.text(2.15, 1.5, f'recall {tp}/5\nFP rate {fp}/81', fontsize=5.3, va='center', ha='left', color='#404040', linespacing=1.15)
    S6.add('f', arm, suc, series='repair successes', n=att, unit='flagged wrong artifacts', status='observed')
letter(fig, L3, R2 - 6, 'f')

# ================================================================== g  task-level heatmap (12 tasks x 5 arms)
ax = mm_axes(fig, X0, R3 + 8, 66, 27)
tr = w.groupby(['arm', 'task_id'])[['ok', 'wrong', 'held']].sum().reset_index()
cmap = LinearSegmentedColormap.from_list('g', ['#F2F6F2', '#3F7A4C'])
norm = BoundaryNorm([4.5, 5.5, 6.5, 7.5, 8.5], cmap.N)
for i, arm in enumerate(ARMS):
    for j, t in enumerate(tasks):
        r = tr[(tr.task_id == t) & (tr.arm == arm)].iloc[0]
        ax.add_patch(Rectangle((j, i), 1, 1, fc=cmap(norm(r.ok)), ec='white', lw=0.7))
        ax.text(j + 0.5, i + 0.53, int(r.ok), ha='center', va='center', fontsize=5.8, color='white' if r.ok >= 7 else INK)
        if r.wrong > 0:
            ax.add_patch(Rectangle((j + 0.07, i + 0.07), 0.86, 0.86, fc='none', ec=C_WRONG, lw=1.0))
        S6.add('g', arm, int(r.ok), series=t, n=8, unit='correct deliveries of 8', status='observed',
               note=f'wrong={int(r.wrong)}; withheld={int(r.held)}')
ax.set_xlim(0, 12); ax.set_ylim(5, 0)
ax.set_xticks(np.arange(12) + 0.5, [t.replace('NT', '') for t in tasks], fontsize=5.6)
ax.set_yticks(np.arange(5) + 0.5, [f'Arm {a}' for a in ARMS], fontsize=5.8); ax.tick_params(length=0, pad=1.5)
for s_ in ax.spines.values():
    s_.set_visible(True); s_.set_linewidth(0.7)
ax.set_xlabel('Held-out task (NT01–NT12)')
ax.add_patch(Rectangle((0.0, -1.25), 0.62, 0.62, fc='none', ec=C_WRONG, lw=1.0, clip_on=False))
ax.text(0.85, -0.94, '≥1 wrong delivery', fontsize=5.6, va='center', ha='left')
for k, v in enumerate([5, 6, 7, 8]):
    x0 = 6.3 + k * 1.0
    ax.add_patch(Rectangle((x0, -1.25), 0.97, 0.62, fc=cmap(norm(v)), ec='white', lw=0.4, clip_on=False))
    ax.text(x0 + 0.485, -0.94, str(v), fontsize=5.4, ha='center', va='center', color='white' if v >= 7 else INK)
ax.text(10.45, -0.94, 'correct of 8', fontsize=5.6, va='center', ha='left')
letter(fig, L1, R3 - 6, 'g')

# ================================================================== h  cost versus wrong delivery, path A->E
ax = mm_axes(fig, 97, R3, 40, H)
cx, cy = 1000 * POINT['cost'], 100 * POINT['wrong']
clo, chi = 1000 * np.percentile(BOOT['cost'], [2.5, 97.5], axis=0)
ylo, yhi = 100 * np.percentile(BOOT['wrong'], [2.5, 97.5], axis=0)
for i in range(4):
    ax.annotate('', xy=(cx[i + 1], cy[i + 1]), xytext=(cx[i], cy[i]),
                arrowprops=dict(arrowstyle='-|>', color='#7F7F7F', lw=0.8, mutation_scale=6, shrinkA=3.5, shrinkB=3.5), zorder=2)
for i, arm in enumerate(ARMS):
    ax.errorbar(cx[i], cy[i], xerr=[[cx[i] - clo[i]], [chi[i] - cx[i]]], yerr=[[cy[i] - ylo[i]], [yhi[i] - cy[i]]],
                fmt='o', ms=4.2, mfc='white' if arm in 'ABC' else INK, mec=INK, mew=0.9, ecolor='#7A7A7A',
                elinewidth=0.6, capsize=1.4, capthick=0.6, zorder=3)
    off = {'A': (4, 3), 'B': (-9, 3), 'C': (4, 3), 'D': (-9, -7), 'E': (4, -6)}[arm]
    ax.annotate(arm, (cx[i], cy[i]), xytext=off, textcoords='offset points', fontsize=6.4, fontweight='bold')
    S6.add('h', arm, cy[i], series='wrong delivery', x=cx[i], lower=ylo[i], upper=yhi[i], n=96, unit='% of workflows',
           note=f'x = model cost per workflow, 1e-3 USD (95% interval {clo[i]:.1f} to {chi[i]:.1f}); central 95% task-cluster bootstrap')
ax.set_xlim(145, 225); ax.set_ylim(-1, 13); ax.set_xticks([160, 180, 200, 220]); ax.set_yticks([0, 4, 8, 12])
frame(ax); ax.set_xlabel('Model cost per workflow (10$^{-3}$ USD)'); ax.set_ylabel('Wrong delivery (%)')
ax.legend(handles=[plt.Line2D([], [], marker='o', ls='none', mfc='white', mec=INK, ms=4, label='without checking'),
                   plt.Line2D([], [], marker='o', ls='none', mfc=INK, mec=INK, ms=4, label='with checking')],
          loc='upper left', borderaxespad=0.4, handletextpad=0.2)
letter(fig, L2, R3 - 6, 'h')

# ================================================================== i  calls (top) and cost composition (bottom)
x = np.arange(5)
axT = mm_axes(fig, 152, R3, 27, 11)
fc_, ac_ = POINT['core_model_calls'], POINT['api_calls']
axT.plot(x, ac_, '-o', color=INK, ms=3.0, mfc='white', mew=0.8, lw=0.8, label='All')
axT.plot(x, fc_, '-s', color='#1D3A5A', ms=2.8, mew=0.8, lw=0.8, label='Frontier')
axT.set_xlim(-0.6, 4.6); axT.set_ylim(0, 8); axT.set_yticks([0, 4, 8]); axT.set_xticks(x, [])
frame(axT, minor_x=False); axT.set_ylabel('Calls', labelpad=6.8)
axT.legend(loc='upper left', ncol=2, fontsize=5.2, handlelength=1.4, borderaxespad=0.2, columnspacing=0.8)
for i, arm in enumerate(ARMS):
    S6.add('i', arm, ac_[i], series='all model calls per workflow', n=96, unit='calls', status='observed')
    S6.add('i', arm, fc_[i], series='frontier calls per workflow', n=96, unit='calls', status='observed')
ax = mm_axes(fig, 152, R3 + 12.5, 27, H - 12.5)
CMP = [('Frontier execution', ['核心执行'], '#1D3A5A'),
       ('Delegated roles, candidates', ['单次委派', '数据专员委派', '方法专员委派', '风险复核委派', 'SHARED'], '#8FA9C4'),
       ('Check, gate, repair', ['初检', '终验', '反馈修复'], '#3C8C8C')]
bottom = np.zeros(5)
for lab, ph, c in CMP:
    v = 1000 * np.array([cost[(cost.scope == a) & cost.phase.isin(ph)].cost_usd.sum() / 96 +
                         (SHARED if ('SHARED' in ph and a != 'A') else 0) for a in ARMS])
    ax.bar(x, v, bottom=bottom, width=0.62, color=c, ec=INK, lw=0.4, label=lab, zorder=2)
    for i, a in enumerate(ARMS):
        S6.add('i', a, v[i] / 1000, series=lab, n=96, unit='USD per workflow',
               note='list prices of 11 Dec 2026 (Supplementary Data 5); shared candidate generation and screening split equally over arms B-E')
    bottom += v
for i, a in enumerate(ARMS):
    ax.text(i, 12, f'{bottom[i]:.0f}' if a == 'A' else mn(100 * (bottom[i] / bottom[0] - 1), '{:+.0f}%'),
            ha='center', va='bottom', fontsize=5.0, color='white', rotation=90)
ax.set_xlim(-0.6, 4.6); ax.set_ylim(0, 300); ax.set_yticks([0, 100, 200, 300]); ax.set_xticks(x, ARMS)
frame(ax, minor_x=False); ax.tick_params(axis='x', length=0)
ax.set_ylabel('Cost (10$^{-3}$ USD)'); ax.set_xlabel('Arm')
ax.legend(loc='upper left', fontsize=5.0, handlelength=0.9, borderaxespad=0.25, labelspacing=0.2, handletextpad=0.3)
letter(fig, L3, R3 - 6, 'i')

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / 'Fig6.pdf'); fig.savefig(OUT / 'Fig6.png', dpi=600); plt.close(fig)
S6.save(SRC / 'Fig6.csv')
print('cost per workflow (1e-3 USD):', np.round(1000 * POINT['cost'], 1))
