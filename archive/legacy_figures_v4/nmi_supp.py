# 原始 V4.1 绘图代码，按原样保留（删去了已由 figS8.py 取代的 build_FigS5 和作者内部模板 build_FigP）。
# 依赖的 nmi_data.py、V4.1 版 nmi_style.py、驱动脚本和原始结果文件均不在本包中，当前不能运行；详见同目录 README.md。
"""Supplementary figures, V4.1 numbering: build_FigS1 -> current S1, build_FigS2 -> current S3,
build_FigS3 -> current S5, build_FigS4 -> current S6. (V4.1 S5 is now figures/figS8.py.)"""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
from matplotlib.ticker import NullFormatter
import matplotlib.pyplot as plt
from scipy import stats
from nmi_style import *
import nmi_data as D

CORE = 'core_count_reanalysis_2026_11_06'
COH_MK = {'Primary': 'o', 'Failed parent': 's', 'Partial coverage': '^'}


# ============================================================================ S1 coverage
def build_FigS1():
    S = Source('FigS1'); fig = new_fig(92)
    e = D.effects()
    ax = ax_mm(fig, 14, 10, 52, 34)
    zero_line(ax, 'y')
    for coh in ['Primary', 'Failed parent', 'Partial coverage']:
        for m in ['Mini', 'DeepSeek', 'Qwen']:
            g = e[(e.cohort == coh) & (e.model_short == m)]
            if g.empty:
                continue
            fill = COL[m] if coh == 'Primary' else 'white'
            ax.scatter(100 * g.SR_control + (-1.2 if m == 'Mini' else 1.2), 100 * g.delta, s=10, marker=COH_MK[coh],
                       facecolors=fill, edgecolors=COL[m], lw=0.6, zorder=3)
            for _, r in g.iterrows():
                S.add('a', r.effect_id, 100 * r.delta, series=f'{coh} / {m}', x=100 * r.SR_control, unit='pp',
                      source='week1_completed/delta_training_data.csv')
    hh = [Line2D([], [], marker='o', ls='none', mfc=COL[m], mec=COL[m], ms=3.2) for m in ['Mini', 'DeepSeek', 'Qwen']] + \
         [Line2D([], [], marker=COH_MK[c], ls='none', mfc='#777' if c == 'Primary' else 'white', mec='#777', ms=3.2)
          for c in COH_MK]
    ax.legend(hh, ['Mini', 'DeepSeek', 'Qwen', 'Primary', 'Failed parent', 'Partial coverage'], ncol=3,
              loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=5.1, borderaxespad=0.1, columnspacing=0.6)
    ax.set_xlim(-6, 106); ax.set_ylim(-85, 85); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([-80, -40, 0, 40, 80]); minor(ax)
    ax.set_xlabel('Frontier success at state (%)'); ax.set_ylabel('Substitution effect $\\Delta$ (pp)')
    letter(fig, ax, 'a')

    ax = ax_mm(fig, 82, 10, 36, 34)
    cohs = ['Primary', 'Failed parent', 'Partial coverage']
    for j, m in enumerate(['Mini', 'DeepSeek', 'Qwen']):
        vals = [((e.cohort == c) & (e.model_short == m)).sum() for c in cohs]
        ax.bar(np.arange(3) + (j - 1) * 0.26, vals, width=0.24, color=COL[m], label=m)
        for i, v in enumerate(vals):
            if v:
                ax.text(i + (j - 1) * 0.26, v + 0.4, str(v), ha='center', fontsize=4.9)
            S.add('b', cohs[i], v, series=m, unit='contrasts', source='week1_completed/delta_training_data.csv')
    ax.set_xticks(range(3), ['Primary', 'Failed\nparent', 'Partial\ncoverage']); clean_cat_axis(ax)
    ax.set_ylim(0, 26); ax.set_yticks([0, 5, 10, 15, 20, 25]); minor(ax, x=False); ax.set_ylabel('Contrasts')
    ax.legend(loc='upper right', fontsize=5.1, borderaxespad=0.3)
    letter(fig, ax, 'b')

    ax = ax_mm(fig, 134, 10, 42, 34)
    a = D.arms()
    tasks = sorted(a.task.unique()); bot = np.zeros(len(tasks))
    for m in ['Frontier', 'Mini', 'DeepSeek']:
        vals = np.array([a[(a.task == t) & (a.model == m)].n.sum() for t in tasks])
        ax.bar(range(len(tasks)), vals, bottom=bot, width=0.7, color=COL[m] if m != 'Frontier' else '#A6A6A6',
               ec='white', lw=0.4, label=m)
        for t, v in zip(tasks, vals):
            S.add('c', str(t), v, series=m, unit='runs', source=f'{CORE}/arm_counts.csv')
        bot += vals
    for i, b in enumerate(bot):
        ax.text(i, b + 1, str(int(b)), ha='center', fontsize=4.9)
    ax.set_xticks(range(len(tasks)), [str(t) for t in tasks]); clean_cat_axis(ax)
    ax.set_ylim(0, 90); ax.set_yticks([0, 20, 40, 60, 80]); minor(ax, x=False)
    ax.set_xlabel('Task'); ax.set_ylabel('Run observations')
    ax.text(0.97, 0.95, f'Total {int(bot.sum())} runs', transform=ax.transAxes, fontsize=5.2, va='top', ha='right')
    ax.legend(loc='upper left', fontsize=5.1, borderaxespad=0.3)
    letter(fig, ax, 'c')

    ax = ax_mm(fig, 30, 60, 50, 26)
    s = D.states()
    acts = ['compute_run', 'data_inspection', 'data_prep', 'fix_rerun', 'method_design']
    cnt = s.step_type.value_counts()
    ax.barh(range(5), [2 * cnt.get(x, 0) for x in acts], color='#8FA9C4', height=0.62)
    for i, x in enumerate(acts):
        ax.text(2 * cnt.get(x, 0) + 0.4, i, f'{2 * cnt.get(x, 0)} ({cnt.get(x, 0)} states)', va='center', fontsize=5.0)
        S.add('d', x, 2 * cnt.get(x, 0), series='contrasts', n=cnt.get(x, 0), unit='contrasts', source=f'{CORE}/arm_counts.csv')
    ax.set_yticks(range(5), [D.ACTION_NAME[x] for x in acts]); ax.set_ylim(4.6, -0.6); clean_cat_axis(ax, 'y')
    ax.set_xlim(0, 34); ax.set_xticks([0, 10, 20, 30]); minor(ax, y=False); ax.set_xlabel('Contrasts in primary cohort')
    letter(fig, ax, 'd', dx=-20)

    ax = ax_mm(fig, 118, 60, 58, 26)
    reps = s.groupby('repository').agg(tasks=('task', 'nunique'), states=('key', 'size')).sort_values('states')
    ax.barh(range(len(reps)), reps.states, color='#1D3A5A', height=0.36, label='States')
    ax.barh(np.arange(len(reps)) + 0.38, reps.tasks, color='#B8892B', height=0.36, label='Tasks')
    for i, (rp, r) in enumerate(reps.iterrows()):
        S.add('e', rp, r.states, series='states', source=f'{CORE}/arm_counts.csv')
        S.add('e', rp, r.tasks, series='tasks', source=f'{CORE}/arm_counts.csv')
    ax.set_yticks(np.arange(len(reps)) + 0.19, reps.index, fontsize=5.3); clean_cat_axis(ax, 'y')
    ax.set_xlim(0, 12); ax.set_xticks([0, 2, 4, 6, 8, 10, 12]); minor(ax, y=False); ax.set_xlabel('Count')
    ax.legend(loc='lower right', fontsize=5.1, borderaxespad=0.3)
    letter(fig, ax, 'e', dx=-36)
    return fig, S, {}


# ============================================================================ S2 prediction robustness
def build_FigS2():
    S = Source('FigS2'); fig = new_fig(92)
    h = D.heldout(); summ = D.load_json(f'{CORE}/summary.json')
    models = [('B0_stage_binomial', 'Stage', '#404040', 'o'), ('B1_proxy_additive', '+ proxies', COL['ochre'], 's'),
              ('B2_proxy_interaction', '+ interaction', COL['purple'], '^'), ('B3_partial_pooling', 'Partial pooling', COL['teal'], 'D')]
    ax = ax_mm(fig, 14, 10, 38, 34)
    ax.plot([-80, 60], [-80, 60], color=COL['grey'], lw=0.6, ls=(0, (3, 2)), zorder=0)
    zero_line(ax, 'x'); zero_line(ax, 'y')
    for key, lab, c, mk in (models[0], models[3]):
        p = 100 * h[f'repository|{key}']
        ax.scatter(p, 100 * h.delta, s=10, marker=mk, facecolors='none' if lab == 'Stage' else c, edgecolors=c, lw=0.6,
                   label=f'{lab} ($r$ = {stats.pearsonr(p, h.delta)[0]:.2f})')
        for e_, x_, y_ in zip(h.effect_id, p, 100 * h.delta):
            S.add('a', e_, y_, series=lab, x=x_, unit='pp', source=f'{CORE}/heldout_delta_predictions.csv', note='repository held out')
    ax.set_xlim(-45, 30); ax.set_ylim(-80, 60); ax.set_xticks([-40, -20, 0, 20]); ax.set_yticks([-75, -50, -25, 0, 25, 50]); minor(ax)
    ax.set_xlabel('Repository-held-out prediction (pp)'); ax.set_ylabel('Observed $\\Delta$ (pp)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=5.0, ncol=1, borderaxespad=0.1, handletextpad=0.2)
    letter(fig, ax, 'a')

    ax = ax_mm(fig, 84, 10, 34, 34)
    pr = summ['point_results']
    for i, (key, lab, c, mk) in enumerate(models):
        t, r = pr['task'][key]['task_balanced_Bernoulli_NLL'], pr['repository'][key]['task_balanced_Bernoulli_NLL']
        ax.plot([t, r], [i, i], color='#8C8C8C', lw=1.0)
        ax.plot(t, i, 'o', ms=3.6, color='#404040', label='Task held out' if i == 0 else None)
        ax.plot(r, i, 'o', ms=3.6, mfc='white', mec='#404040', mew=0.8, label='Repository held out' if i == 0 else None)
        S.add('b', lab, t, series='task holdout', unit='nats', source=f'{CORE}/summary.json')
        S.add('b', lab, r, series='repository holdout', unit='nats', source=f'{CORE}/summary.json')
    ax.set_yticks(range(4), [m[1] for m in models]); ax.set_ylim(3.6, -0.9); clean_cat_axis(ax, 'y')
    ax.set_xlim(0.595, 0.685); ax.set_xticks([0.60, 0.62, 0.64, 0.66, 0.68]); minor(ax, y=False)
    ax.set_xlabel('Bernoulli NLL (nats)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.0, borderaxespad=0.1, handletextpad=0.1)
    letter(fig, ax, 'b', dx=-24)

    ax = ax_mm(fig, 142, 10, 34, 34)
    js = summ['Jeffreys_label_sensitivity']
    for i, (key, lab, c, mk) in enumerate(models):
        q = js[key]; lo, hi = [100 * x for x in q['label_uncertainty_percentile_95']]; md = 100 * q['median_RMSE']
        ax.plot([lo, hi], [i, i], color=c, lw=1.0); ax.plot(md, i, mk, color=c, ms=3.6)
        S.add('c', lab, md, lower=lo, upper=hi, unit='pp', status='computed', source=f'{CORE}/summary.json',
              note='conditional Jeffreys label draws; predictions fixed')
    ax.set_yticks(range(4), [m[1] for m in models]); ax.set_ylim(3.6, -0.6); clean_cat_axis(ax, 'y')
    ax.set_xlim(23, 42); ax.set_xticks([25, 30, 35, 40]); minor(ax, y=False); ax.set_xlabel('Conditional RMSE (pp)')
    letter(fig, ax, 'c', dx=-24)

    ax = ax_mm(fig, 40, 58, 110, 28)
    d = D.fig_csv('FigS2', 'd')
    series = list(d.series.unique()); tasks = sorted(d.label.astype(int).unique())
    norm = Normalize(0, 45)
    for i, sname in enumerate(series):
        for j, t in enumerate(tasks):
            v = d[(d.series == sname) & (d.label.astype(int) == t)].value.iloc[0]
            ax.add_patch(Rectangle((j, i), 1, 1, fc=SEQ(norm(v)), ec='white', lw=0.6))
            ax.text(j + 0.5, i + 0.5, f'{v:.0f}', ha='center', va='center', fontsize=4.8, color='white' if v > 28 else '#1A1A1A')
            S.add('d', str(t), v, series=sname, unit='pp', source='FigS2.csv panel d')
    ax.set_xlim(0, len(tasks)); ax.set_ylim(len(series), 0)
    ax.set_xticks(np.arange(len(tasks)) + 0.5, [str(t) for t in tasks]); ax.set_xlabel('Held-out task')
    ax.set_yticks(np.arange(len(series)) + 0.5, [s.replace(' holdout', '') for s in series], fontsize=5.0)
    ax.tick_params(which='both', length=0)
    cax = ax_mm(fig, 153, 60, 1.8, 24)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), cax=cax, ticks=[0, 20, 40])
    cb.outline.set_linewidth(0.5); cax.tick_params(length=1.5, labelsize=5, direction='out'); cax.set_title('RMSE', fontsize=5, pad=2)
    letter(fig, ax, 'd', dx=-28)
    return fig, S, {}


# ============================================================================ S3 class-size specification control
def build_FigS3():
    S = Source('FigS3'); fig = new_fig(62)
    m = D.load_json('maimonides_policy_preflight_20261120/results.json')
    fits = m['fits'] + m['piecewise_without_ses']
    spec = ['linear', 'quadratic', 'piecewise', 'piecewise_without_ses']
    sname = {'linear': 'Linear', 'quadratic': 'Quadratic', 'piecewise': 'Piecewise', 'piecewise_without_ses': 'Piecewise, no SES'}
    oc = {'avgverb': ('Language', COL['DeepSeek'], 'o'), 'avgmath': ('Mathematics', COL['Mini'], 's')}
    ax = ax_mm(fig, 30, 10, 48, 40)
    zero_line(ax, 'x')
    for f in fits:
        i = spec.index(f['specification']) + (-0.14 if f['outcome'] == 'avgverb' else 0.14)
        lab, c, mk = oc[f['outcome']]
        ax.plot([f['lower'], f['upper']], [i, i], color=c, lw=1.0)
        ax.plot(f['estimate'], i, mk, color=c, mfc='white' if 'without' in f['specification'] else c, ms=3.6, mew=0.8)
        S.add('a', sname[f['specification']], f['estimate'], series=lab, lower=f['lower'], upper=f['upper'],
              n=f['sample_size'], unit='coefficient per pupil', source='maimonides_policy_preflight_20261120/results.json',
              note=f"schools={f['schools']}; school-clustered 95% CI")
    ax.set_yticks(range(4), [sname[s] for s in spec]); ax.set_ylim(3.5, -0.5); clean_cat_axis(ax, 'y')
    ax.set_xlim(-0.6, 0.12); ax.set_xticks([-0.6, -0.4, -0.2, 0]); minor(ax, y=False)
    ax.set_xlabel('Class-size coefficient (score per pupil)')
    ax.legend([Line2D([], [], marker=v[2], color=v[1], ms=3.4) for v in oc.values()], [v[0] for v in oc.values()],
              loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.1, borderaxespad=0.1)
    letter(fig, ax, 'a', dx=-25)

    ax = ax_mm(fig, 94, 10, 30, 40)
    for f in fits:
        i = spec.index(f['specification']) + (-0.18 if f['outcome'] == 'avgverb' else 0.18)
        lab, c, mk = oc[f['outcome']]
        ax.barh(i, f['clustered_se'], height=0.34, color=c)
        S.add('b', sname[f['specification']], f['clustered_se'], series=lab, n=f['schools'], unit='SE',
              source='maimonides_policy_preflight_20261120/results.json', note=f"classrooms={f['sample_size']}")
    ax.set_yticks(range(4), ['', '', '', '']); ax.set_ylim(3.5, -0.5); clean_cat_axis(ax, 'y')
    ax.set_xlim(0, 0.16); ax.set_xticks([0, 0.05, 0.10, 0.15]); minor(ax, y=False); ax.set_xlabel('School-clustered SE')
    letter(fig, ax, 'b', dx=-5)

    ax = ax_mm(fig, 142, 10, 34, 40)
    md = m['max_independent_absolute_differences']
    keys = ['estimate', 'clustered_se', 'lower', 'upper']
    ax.bar(range(4), [md[k] for k in keys], width=0.6, color='#8FA9C4', ec='#1D3A5A', lw=0.6)
    ax.axhline(np.finfo(float).eps, color='#9A9A9A', lw=0.5, ls=':')
    for i, k in enumerate(keys):
        S.add('c', k, md[k], series='Python vs base R', unit='absolute difference', source='maimonides_policy_preflight_20261120/results.json')
    ax.set_yscale('log'); ax.set_ylim(1e-16, 1e-10); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(4), ['Estimate', 'SE', 'Lower', 'Upper']); clean_cat_axis(ax)
    ax.set_ylabel('Max. |Python \u2212 R|')
    letter(fig, ax, 'c')
    return fig, S, {}


# ============================================================================ S4 verified reuse
def build_FigS4():
    S = Source('FigS4'); fig = new_fig(92)
    order = ['full', 'exact_cache', 'active_only', 'certificate']
    oname = {'full': 'Full', 'exact_cache': 'Cache', 'active_only': 'Active set', 'certificate': 'Certificate'}
    pcol = {'basque': COL['DeepSeek'], 'california': COL['ochre'], 'combined': '#404040'}
    for pi, (panel, unit, ylab) in enumerate((('a', 'solver calls', 'Solver calls'), ('b', 'ms', 'Median block runtime (ms)'))):
        d = D.fig_csv('FigS5', panel)
        ax = ax_mm(fig, 14 + pi * 56, 10, 40, 32)
        for j, p in enumerate(['basque', 'california', 'combined']):
            for i, o in enumerate(order):
                q = d[(d.label == o) & (d.series == p)]
                if q.empty:
                    continue
                val = q.value.iloc[0]
                ax.bar(i + (j - 1) * 0.26, val, width=0.24, color=pcol[p], label=p.capitalize() if i == 0 else None)
                S.add(panel, o, val, series=p, unit=unit, source='synthetic_verified_reuse_20261119 (tabulated in data/FigS5.csv)')
        ax.set_xticks(range(4), [oname[o] for o in order], fontsize=5.6); clean_cat_axis(ax); minor(ax, x=False)
        ax.set_ylabel(ylab); ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.1, borderaxespad=0.1)
        letter(fig, ax, panel)

    ax = ax_mm(fig, 136, 10, 40, 32)
    d = D.fig_csv('FigS5', 'c')
    zero_line(ax, 'x')
    for i, p in enumerate(['basque', 'california', 'combined']):
        r = d[d.label == p].iloc[0]
        ax.plot([r.lower, r.upper], [i, i], color=pcol[p], lw=1.4); ax.plot(r.value, i, 'o', color=pcol[p], ms=3.8)
        ax.text(0.99, i - 0.3, r.note.replace('positive blocks=', '') + '/20 > 0', fontsize=5.0, va='center', ha='right', color='#444',
                transform=ax.get_yaxis_transform())
        S.add('c', p, r.value, lower=r.lower, upper=r.upper, n=20, unit='ms', source='synthetic_verified_reuse_20261119 (tabulated in data/FigS5.csv)', note='median and IQR; ' + str(r.note))
    ax.set_yticks(range(3), ['Basque', 'California', 'Combined']); ax.set_ylim(2.6, -0.6); clean_cat_axis(ax, 'y')
    ax.set_xlim(-0.1, 1.0); ax.set_xticks([0, 0.25, 0.5, 0.75]); minor(ax, y=False)
    ax.set_xlabel('Time saved vs active set (ms)')
    letter(fig, ax, 'c', dx=-17)

    ax = ax_mm(fig, 40, 58, 100, 28)
    raw = pd.read_csv(D.RAW / 'synthetic_verified_reuse_20261119' / 'details.csv')
    ls = {'full': '-', 'exact_cache': (0, (4, 2)), 'active_only': (0, (1, 1)), 'certificate': (0, (5, 1, 1, 1))}
    for o in order:
        x = np.sort(np.maximum(raw[raw.policy == o].max_path_difference.astype(float).values, 1e-16))
        y = np.arange(1, len(x) + 1) / len(x) * 100
        ax.step(x, y, where='post', color='#404040' if o in ('full', 'exact_cache') else COL['DeepSeek'], ls=ls[o], lw=1.0, label=oname[o])
        for xx, yy in zip(x, y):
            S.add('d', o, yy, x=xx, unit='% of perturbations', status='computed', source='synthetic_verified_reuse_20261119/details.csv',
                  note='x = max absolute annual-path difference; zeros plotted at 1e-16')
    ax.set_xscale('log'); ax.set_xlim(5e-17, 1e-9); ax.set_ylim(0, 104); ax.set_yticks([0, 25, 50, 75, 100])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('Max. absolute annual-path difference'); ax.set_ylabel('Cumulative cases (%)')
    ax.legend(loc='center right', fontsize=5.1, borderaxespad=0.3)
    letter(fig, ax, 'd', dx=-12)
    return fig, S, {}
