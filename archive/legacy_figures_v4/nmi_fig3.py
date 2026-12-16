# 原始 V4.1 绘图代码，按原样保留（仅删去作者内部内容）。依赖的 nmi_data.py、V4.1 版 nmi_style.py、
# 调用 build() 的驱动脚本和原始结果文件均不在本包中，因此当前不能运行；详见同目录 README.md。
"""Fig. 3 - Predictive value of retrospective checkability and recovery annotations."""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
from scipy import stats
from nmi_style import *
import nmi_data as D

MODELS = [('B0_stage_binomial', 'Stage'), ('B1_proxy_additive', '+ proxies'),
          ('B2_proxy_interaction', '+ interaction'), ('B3_partial_pooling', 'Partial pooling')]
MCOL = {'Stage': '#404040', '+ proxies': '#B8892B', '+ interaction': '#76609A', 'Partial pooling': '#3C8C8C'}
MMK = {'Stage': 'o', '+ proxies': 's', '+ interaction': '^', 'Partial pooling': 'D'}
CORE = 'core_count_reanalysis_2026_11_06'


def build():
    S = Source('Fig3')
    h = D.heldout()
    summ = D.load_json(f'{CORE}/summary.json')
    fig = new_fig(114)

    # ------------------------------------------------------------- a: predicted vs observed
    ax = ax_mm(fig, 14, 8, 40, 38)
    ax.plot([-80, 60], [-80, 60], color=COL['grey'], lw=0.6, ls=(0, (3, 2)), zorder=0)
    zero_line(ax, 'x'); zero_line(ax, 'y')
    ann = []
    for key, lab in (('B0_stage_binomial', 'Stage'), ('B3_partial_pooling', 'Partial pooling')):
        pred = 100 * h[f'task|{key}']; obs = 100 * h.delta
        ax.scatter(pred, obs, s=10, marker=MMK[lab], facecolors='none' if lab == 'Stage' else MCOL[lab],
                   edgecolors=MCOL[lab], lw=0.6, alpha=0.95, label=lab, zorder=3)
        r = stats.pearsonr(pred, obs)[0]; ann.append((lab, r))
        for e, p_, o_ in zip(h.effect_id, pred, obs):
            S.add('a', e, o_, series=lab, x=p_, unit='pp', source=f'{CORE}/heldout_delta_predictions.csv',
                  note='x = task-held-out prediction; value = observed effect')
        S.add('a', 'Pearson r', r, series=lab, n=44, status='computed')
    ax.set_xlim(-45, 30); ax.set_ylim(-80, 60)
    ax.set_xticks([-40, -20, 0, 20]); ax.set_yticks([-75, -50, -25, 0, 25, 50]); minor(ax)
    ax.set_xlabel('Held-out prediction (pp)'); ax.set_ylabel('Observed $\\Delta$ (pp)')
    ax.legend(loc='upper left', borderaxespad=0.3, handletextpad=0.2)
    ax.text(-43, -77, '\n'.join(f'{l}: $r$ = {r:.2f}' for l, r in ann), fontsize=5.2, ha='left', va='bottom')
    letter(fig, ax, 'a')

    # ------------------------------------------------------------- b: RMSE under two holdouts (dumbbell)
    ax = ax_mm(fig, 84, 8, 36, 38)
    pr = summ['point_results']
    for i, (key, lab) in enumerate(MODELS):
        t, r = 100 * pr['task'][key]['task_balanced_delta_RMSE'], 100 * pr['repository'][key]['task_balanced_delta_RMSE']
        ax.plot([t, r], [i, i], color='#8C8C8C', lw=1.0, zorder=1)
        ax.plot(t, i, 'o', ms=3.6, mfc=COL['Frontier'], mec=COL['Frontier'], zorder=3, label='Task held out' if i == 0 else None)
        ax.plot(r, i, 'o', ms=3.6, mfc='white', mec=COL['Frontier'], mew=0.8, zorder=3, label='Repository held out' if i == 0 else None)
        S.add('b', lab, t, series='task holdout', unit='pp', source=f'{CORE}/summary.json')
        S.add('b', lab, r, series='repository holdout', unit='pp', source=f'{CORE}/summary.json')
    ax.set_yticks(range(4), [l for _, l in MODELS]); ax.set_ylim(3.6, -0.9)
    ax.set_xlim(25.3, 27.9); ax.set_xticks([25.5, 26.5, 27.5]); minor(ax, y=False); clean_cat_axis(ax, 'y')
    ax.set_xlabel('Task-balanced RMSE (pp)')
    ax.legend(loc='upper right', borderaxespad=0.3, handletextpad=0.1, fontsize=5.3)
    letter(fig, ax, 'b', dx=-24)

    # ------------------------------------------------------------- c: full-refit bootstrap distributions
    bt = pd.read_csv(D.CORE / 'task_run_bootstrap.csv')
    ax = ax_mm(fig, 137, 8, 39, 38)
    zero_line(ax, 'y')
    for i, (key, lab) in enumerate(MODELS[1:]):
        v = 100 * bt[bt.variant == key].RMSE_difference.values
        vp = ax.violinplot(v, positions=[i], widths=0.72, showextrema=False, bw_method=0.35)
        for b in vp['bodies']:
            b.set_facecolor('#E3E3E3'); b.set_edgecolor(MCOL[lab]); b.set_linewidth(0.7); b.set_alpha(1)
        q = np.percentile(v, [2.5, 25, 50, 75, 97.5])
        ax.plot([i, i], [q[0], q[4]], color=MCOL[lab], lw=0.8)
        ax.add_patch(Rectangle((i - 0.06, q[1]), 0.12, q[3] - q[1], fc=MCOL[lab], ec=MCOL[lab], lw=0.5, zorder=3))
        ax.plot(i, q[2], 'o', ms=2.6, mfc='white', mec='white', zorder=4)
        ax.text(i, q[4] + 0.6, f'{(v > 0).mean() * 100:.0f}%', ha='center', va='bottom', fontsize=5.1)
        S.add('c', lab, q[2], lower=q[0], upper=q[4], n=len(v), unit='pp', status='computed',
              source=f'{CORE}/task_run_bootstrap.csv', note=f'IQR {q[1]:.2f} to {q[3]:.2f}; share>0 = {(v > 0).mean():.3f}')
    ax.set_xticks(range(3), ['+ proxies', '+ inter-\naction', 'Partial\npooling'], rotation=0, fontsize=5.6); clean_cat_axis(ax)
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(-8, 15); ax.set_yticks([-5, 0, 5, 10, 15]); minor(ax, x=False)
    ax.set_ylabel('RMSE change from stage (pp)')
    letter(fig, ax, 'c')

    # ------------------------------------------------------------- d: calibration
    cal = D.fig_csv('Fig3', 'd')
    ax = ax_mm(fig, 13, 63, 32, 38)
    ax.plot([-60, 30], [-60, 30], color=COL['grey'], lw=0.6, ls=(0, (3, 2)), zorder=0)
    zero_line(ax, 'y')
    for lab, off in (('Stage', -0.8), ('Partial pooling', 0.8)):
        g = cal[cal.series == lab].copy(); g['x'] = g.x.astype(float); g = g.sort_values('x')
        ax.errorbar(g.x + off, g.value, yerr=[g.value - g.lower, g.upper - g.value], fmt=MMK[lab] + '-',
                    color=MCOL[lab], mfc='white' if lab == 'Stage' else MCOL[lab], mec=MCOL[lab], ms=3.2,
                    lw=0.9, elinewidth=0.7, capsize=1.6, label=lab)
        for _, r in g.iterrows():
            ax.text(r.x + off + 1.2, r.value + 1.0, f'{int(r.n)}', fontsize=4.8, color=MCOL[lab])
            S.add('d', r.label, r.value, series=lab, x=r.x, lower=r.lower, upper=r.upper, n=r.n, unit='pp',
                  status='computed', source='Fig3.csv panel d', note='11 contrasts per bin; n = tasks represented in the bin (a task can contribute to several bins); task bootstrap, 4,000 draws; predictions fixed')
    ax.set_xlim(-30, 12); ax.set_ylim(-50, 25); ax.set_xticks([-30, -20, -10, 0, 10]); ax.set_yticks([-40, -20, 0, 20]); minor(ax)
    ax.set_xlabel('Mean predicted $\\Delta$ in bin (pp)'); ax.set_ylabel('Mean observed $\\Delta$ (pp)')
    ax.text(1.0, 1.015, '11 contrasts per bin; numbers = tasks per bin', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=4.8, color='#444')
    ax.legend(loc='lower right', borderaxespad=0.3, handletextpad=0.3)
    letter(fig, ax, 'd')

    # ------------------------------------------------------------- e: damage capture by risk ranking
    ax = ax_mm(fig, 57, 63, 32, 38)
    dmg = np.clip(-h.delta, 0, None) * h.wt; tot = dmg.sum(); n = len(h)
    xs = np.r_[0, np.arange(1, n + 1) / n * 100]
    ax.plot([0, 100], [0, 100], color=COL['grey'], lw=0.6, ls=(0, (3, 2)), zorder=0)
    orc = np.r_[0, np.cumsum(np.sort(dmg.values)[::-1]) / tot * 100]
    ax.plot(xs, orc, color='#000000', lw=0.9, ls=(0, (1, 1)), label='Oracle')
    for key, lab in MODELS:
        o = np.argsort(h[f'task|{key}'].values, kind='stable')
        y = np.r_[0, np.cumsum(dmg.values[o]) / tot * 100]
        ax.step(xs, y, where='post', color=MCOL[lab], lw=0.95, label=lab)
        for xx, yy in zip(xs[1:], y[1:]):
            S.add('e', lab, yy, series='task holdout', x=xx, unit='% task-weighted damage', status='computed',
                  source=f'{CORE}/heldout_delta_predictions.csv', note='x = % of 44 contrasts flagged, most negative prediction first')
    for xx, yy in zip(xs[1:], orc[1:]):
        S.add('e', 'Oracle', yy, x=xx, unit='% task-weighted damage', status='computed')
    ax.axvline(25, color='#999', lw=0.5, ls=':', zorder=0)
    ax.set_xlim(0, 100); ax.set_ylim(0, 104); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 25, 50, 75, 100]); minor(ax)
    ax.set_xlabel('Contrasts flagged as risky (%)'); ax.set_ylabel('Damage captured (%)')
    ax.legend(loc='lower right', fontsize=5.0, borderaxespad=0.2, handlelength=1.1, labelspacing=0.15)
    ax.text(50, 100, 'Random', rotation=0, fontsize=5.0, color='#777', ha='center', va='top') if False else None
    letter(fig, ax, 'e')

    # ------------------------------------------------------------- f: residual by action type
    ax = ax_mm(fig, 101, 63, 27, 38)
    zero_line(ax, 'y')
    acts = ['compute_run', 'data_inspection', 'data_prep', 'fix_rerun', 'method_design']
    h['res'] = 100 * (h.delta - h['task|B0_stage_binomial'])
    rng = np.random.default_rng(3)
    for i, a in enumerate(acts):
        for m in MODEL_ORDER:
            g = h[(h.step_type == a) & (h.model_short == m)]
            xc = i + (-0.17 if m == 'Mini' else 0.17)
            ax.scatter(xc + rng.uniform(-0.06, 0.06, len(g)), g.res, s=6, marker=MK[m],
                       facecolors='white' if m == 'Mini' else COL[m], edgecolors=COL[m], lw=0.5, zorder=3,
                       label=m if i == 0 else None)
            for e, rr in zip(g.effect_id, g.res):
                S.add('f', a, rr, series=m, unit='pp', status='computed', source=f'{CORE}/heldout_delta_predictions.csv',
                      note='observed minus task-held-out stage prediction')
        g = h[h.step_type == a]
        ax.plot([i - 0.33, i + 0.33], [g.res.mean()] * 2, color='#000', lw=1.1, zorder=4)
        ax.text(i, 47, f'{len(g)}', ha='center', fontsize=5.0, color='#444')
    ax.set_xticks(range(5), [D.ACTION_NAME[a] for a in acts], rotation=40, ha='right', fontsize=5.6)
    ax.tick_params(axis='x', pad=1); clean_cat_axis(ax)
    ax.set_xlim(-0.6, 4.6); ax.set_ylim(-75, 55); ax.set_yticks([-60, -30, 0, 30]); minor(ax, x=False)
    ax.set_ylabel('Residual, stage model (pp)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, borderaxespad=0.1, handletextpad=0.1, fontsize=5.2, columnspacing=0.6)
    letter(fig, ax, 'f', dx=-10)

    # ------------------------------------------------------------- g: annotation association
    ax = ax_mm(fig, 158, 63, 18, 38)
    feats = ['F1', 'F2', 'F3', 'F4', 'F5', 'F6']
    fnames = {'F1': 'Objective test', 'F2': 'Artifact stage', 'F3': 'Feedback', 'F4': 'Localization',
              'F5': 'State depend.', 'F6': 'Recoverability'}
    norm = Normalize(-0.6, 0.6)
    cols = [('Mini', h[h.model_short == 'Mini']), ('DeepSeek', h[h.model_short == 'DeepSeek']), ('Both', h)]
    for i, f in enumerate(feats):
        for j, (lab, g) in enumerate(cols):
            rho, p = stats.spearmanr(g[f], g.delta.round(9))
            ax.add_patch(Rectangle((j, i), 1, 1, fc=DIV(norm(rho)), ec='white', lw=0.9))
            ax.text(j + 0.5, i + 0.5, f'{rho:+.2f}'.replace('+0', '+').replace('-0', '\u22120'), ha='center', va='center', fontsize=5.0)
            S.add('g', f, rho, series=lab, n=len(g), status='computed', unit='Spearman rho',
                  source='arm-level annotations; week1_completed/delta_training_data.csv', note=f'P = {p:.2f}')
    ax.set_xlim(0, 3); ax.set_ylim(6, 0)
    ax.set_xticks([0.5, 1.5, 2.5], ['Mini', 'DS', 'All'], fontsize=5.6)
    ax.set_yticks(np.arange(6) + 0.5, [f'{f} {fnames[f]}' for f in feats], fontsize=5.3)
    ax.tick_params(which='both', length=0)
    ax.set_xlabel("Spearman $\\rho$ with $\\Delta$")
    letter(fig, ax, 'g', dx=-25)
    return fig, S, {}
