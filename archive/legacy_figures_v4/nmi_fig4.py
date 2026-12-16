# 原始 V4.1 绘图代码，按原样保留（仅删去作者内部内容）。依赖的 nmi_data.py、V4.1 版 nmi_style.py、
# 调用 build() 的驱动脚本和原始结果文件均不在本包中，因此当前不能运行；详见同目录 README.md。
"""Fig. 4 - Diagnostic recovery and artifact delivery in paired scientific reviews."""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as MPath
from nmi_style import *
import nmi_data as D

SRC = 'delegation_headroom_20261120/results.json'
# row baselines (mm from top) shared by every panel letter in that row
ROW1, ROW2, ROW3 = 4, 48, 98
STAT_COL = {'Correct': '#4E8A5A', 'Science error': '#B4463C', 'No artifact': '#B8892B', 'Not reviewed': '#FFFFFF'}
PASS, FAIL = '#3F6690', '#E9E9E9'
TASKS = ['meta_research', 'nsw', 'admissions', 'nhefs', 'plant', 'archaeology', 'policy_shock', 'star']
TNAME = {'meta_research': 'Meta-res.', 'nsw': 'NSW', 'admissions': 'Admiss.', 'nhefs': 'NHEFS', 'plant': 'Plant',
         'archaeology': 'Archaeol.', 'policy_shock': 'Pol. shock', 'star': 'STAR'}


def panel_table():
    r = D.load_json(SRC)
    rows = pd.DataFrame(r['review_comparison']['normalized_panel'])
    init = D.fig_csv('Fig4', 'a')
    init = init[init.series == 'Initial']
    init['task'] = init.label.str.split(' / ').str[0]
    init['gen'] = init.label.str.split(' / ').str[1]
    rows = rows.merge(init[['task', 'gen', 'value']].rename(columns={'gen': 'generator', 'value': 'initial'}),
                      on=['task', 'generator'])
    status_map = {'passed': 'Correct', 'interface_failure': 'Correct', 'scientific_error': 'Science error',
                  'no_artifact': 'No artifact'}
    rows['status'] = rows.first_step_status.map(status_map)
    rows['alias'] = rows.first_step_status == 'interface_failure'
    return r, rows


def build():
    S = Source('Fig4')
    r, P = panel_table()
    fig = new_fig(141)

    # ---------------------------------------------------------------- a: candidate x condition matrix
    ax = ax_mm(fig, 25, 12, 92, 26)
    cols = [(t, g) for t in TASKS for g in ('F', 'mini')]
    rowsy = ['Initial status', 'Initial', 'Ordinary', 'Diagnostic']
    for j, (t, g) in enumerate(cols):
        q = P[(P.task == t) & (P.generator == g)].iloc[0]
        ax.add_patch(Rectangle((j, 0), 1, 1, fc=STAT_COL[q.status], ec='white', lw=0.8))
        if q.alias:
            ax.text(j + 0.5, 0.5, '\u2020', ha='center', va='center', fontsize=6, color='white')
        vals = [q.initial / 100, q.ordinary, q.diagnostic]
        for i, v in enumerate(vals, start=1):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                ax.add_patch(Rectangle((j, i), 1, 1, fc='white', ec='#B0B0B0', lw=0.5, hatch='//////'))
                S.add('a', f'{t} / {g}', np.nan, series=rowsy[i], status='not reviewed', source=SRC,
                      note='no matched feedback generated')
            else:
                ax.add_patch(Rectangle((j, i), 1, 1, fc=PASS if v >= 0.5 else FAIL, ec='white', lw=0.8))
                S.add('a', f'{t} / {g}', 100 * float(v), series=rowsy[i], unit='pass=100', source=SRC)
        S.add('a', f'{t} / {g}', np.nan, series='Initial status', note=q.status + (' (alias-normalized)' if q.alias else ''))
    ax.set_xlim(0, 16); ax.set_ylim(4, 0)
    ax.set_yticks(np.arange(4) + 0.5, rowsy); ax.set_xticks(np.arange(16) + 0.5, ['F', 'M'] * 8, fontsize=5.3)
    ax.tick_params(which='both', length=0)
    for k, t in enumerate(TASKS):
        ax.text(2 * k + 1, 4.95, TNAME[t], ha='center', va='top', fontsize=5.3, transform=ax.transData)
        if k:
            ax.axvline(2 * k, color='#000', lw=0.6)
    ax.axvline(10, color='#000', lw=1.4)
    ax.text(5, -0.35, 'Paired reviews (5 tasks)', ha='center', va='bottom', fontsize=5.6)
    ax.text(13, -0.35, 'Initial step only (3 tasks)', ha='center', va='bottom', fontsize=5.6)
    hh = [Rectangle((0, 0), 1, 1, fc=STAT_COL[k], ec='none') for k in ('Correct', 'Science error', 'No artifact')] + \
         [Rectangle((0, 0), 1, 1, fc=PASS, ec='none'), Rectangle((0, 0), 1, 1, fc=FAIL, ec='none'),
          Rectangle((0, 0), 1, 1, fc='white', ec='#B0B0B0', hatch='//////', lw=0.5)]
    fig.legend(hh, ['Correct', 'Science error', 'No artifact', 'Pass', 'Fail', 'Not reviewed'],
               loc='upper left', bbox_to_anchor=(119 / FIG_W, 1 - 12 / 146), fontsize=5.4, handlelength=1.0,
               handleheight=0.9, labelspacing=0.3)
    letter(fig, (3, ROW1), 'a')

    # ---------------------------------------------------------------- b: first-step composition by scoring rule
    ax = ax_mm(fig, 148, 12, 28, 26)
    fs, fn = r['first_step'], r['first_step_with_interface_normalization_sensitivity']
    comp = [('F\nstrict', fs['F']['initial_correct'], fs['F']['scientific_errors'], fs['F']['interface_or_missing_artifact']),
            ('F\nnorm.', fn['F']['initial_correct'], fn['F']['scientific_errors'], fn['F']['missing_artifact']),
            ('Mini\nstrict', fs['mini']['initial_correct'], fs['mini']['scientific_errors'], fs['mini']['interface_or_missing_artifact']),
            ('Mini\nnorm.', fn['mini']['initial_correct'], fn['mini']['scientific_errors'], fn['mini']['missing_artifact'])]
    for i, (lab, c, e, m) in enumerate(comp):
        bot = 0
        for v, k in ((c, 'Correct'), (e, 'Science error'), (m, 'No artifact')):
            if v:
                ax.bar(i, v, bottom=bot, width=0.66, color=STAT_COL[k], ec='white', lw=0.5)
                ax.text(i, bot + v / 2, str(v), ha='center', va='center', fontsize=5.3, color='white')
            S.add('b', lab.replace('\n', ' '), v, series=k, unit='candidates', source=SRC)
            bot += v
    ax.set_xticks(range(4), [c[0] for c in comp], fontsize=5.4); clean_cat_axis(ax)
    ax.set_ylim(0, 8.6); ax.set_yticks([0, 2, 4, 6, 8]); ax.set_xlim(-0.55, 3.55)
    ax.set_ylabel('Initial candidates')
    letter(fig, (137, ROW1), 'b')

    # ---------------------------------------------------------------- c: recovery by initial state and review
    ax = ax_mm(fig, 13, 55, 50, 36)
    fb = D.fig_csv('Fig4', 'b')
    det = {x['case']: x['deterministic'] for x in r['fresh_same_endpoint_scientific_repairs']}
    groups = [('Correct', 5), ('Science error', 2), ('No artifact', 3)]
    conds = [('Ordinary', '#9A9A9A'), ('Placebo', '#FFFFFF'), ('Diagnostic', '#3F6690'), ('Deterministic', '#4E8A5A')]
    wbar = 0.2
    for gi, (g, n) in enumerate(groups):
        for ci, (c, colr) in enumerate(conds):
            x = gi + (ci - 1.5) * wbar
            if c == 'Deterministic':
                v = 100 * np.mean(list(det.values())) if g == 'Science error' else None
                k = int(sum(det.values())) if g == 'Science error' else None
            else:
                q = fb[(fb.label == g) & (fb.series == c)]
                v = q.value.iloc[0] if len(q) else None
                k = int(round(v * n / 100)) if v is not None else None
            if v is None:
                ax.text(x, 2, 'n.a.', ha='center', va='bottom', fontsize=4.6, rotation=90, color='#777')
                continue
            ax.bar(x, v, width=wbar * 0.9, color=colr, ec='#333333' if c == 'Placebo' else colr, lw=0.6)
            ax.text(x, v + 2, f'{k}/{n}', ha='center', va='bottom', fontsize=4.8, rotation=90)
            S.add('c', g, v, series=c, n=n, unit='%', status='computed', source='Fig4.csv panel b; ' + SRC)
    ax.set_xticks(range(3), [f'{g}\n($n$ = {n})' for g, n in groups], fontsize=5.6); clean_cat_axis(ax)
    ax.set_ylim(0, 118); ax.set_yticks([0, 25, 50, 75, 100]); minor(ax, x=False); ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel('Successful endpoint (%)')
    ax.legend([Rectangle((0, 0), 1, 1, fc=c, ec='#333333' if c == '#FFFFFF' else c, lw=0.6) for _, c in conds],
              [c for c, _ in conds], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=5.2,
              handlelength=0.9, columnspacing=0.6, borderaxespad=0.1)
    letter(fig, (3, ROW2), 'c')

    # ---------------------------------------------------------------- d: alluvial initial -> diagnostic endpoint
    ax = ax_mm(fig, 80, 55, 42, 36)
    ax.axis('off')
    flows = D.fig_csv('Fig4', 'd')
    left = ['Correct', 'Science error', 'No artifact']; right = ['Correct', 'No artifact', 'Unreviewed']
    lcount = {k: flows[flows.label == k].value.sum() for k in left}
    rcount = {k: flows[flows.series == k].value.sum() for k in right}
    tot = sum(lcount.values()); gapn = 0.9; scale = 1.0
    def stack(keys, cnt):
        y, pos = 0, {}
        for k in keys:
            pos[k] = [y, y + cnt[k]]; y += cnt[k] + gapn
        return pos, y - gapn
    lp, lh = stack(left, lcount); rp, rh = stack(right, rcount)
    xl, xr, bw = 0.0, 1.0, 0.06
    rcol = {'Correct': STAT_COL['Correct'], 'No artifact': STAT_COL['No artifact'], 'Unreviewed': '#BDBDBD'}
    lcur = {k: v[0] for k, v in lp.items()}; rcur = {k: v[0] for k, v in rp.items()}
    for _, f in flows.iterrows():
        v = f.value; y0l = lcur[f.label]; y0r = rcur[f.series]
        lcur[f.label] += v; rcur[f.series] += v
        xs = [xl + bw, 0.5, 0.5, xr - bw]
        verts = [(xl + bw, y0l), (0.5, y0l), (0.5, y0r), (xr - bw, y0r), (xr - bw, y0r + v), (0.5, y0r + v),
                 (0.5, y0l + v), (xl + bw, y0l + v), (xl + bw, y0l)]
        codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4,
                 MPath.CURVE4, MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), fc=STAT_COL[f.label], alpha=0.35, ec='none'))
        S.add('d', f.label, v, series=f.series, unit='candidates', source='Fig4.csv panel d')
    for k, (a, b) in lp.items():
        ax.add_patch(Rectangle((xl, a), bw, b - a, fc=STAT_COL[k], ec='none'))
        ax.text(xl - 0.03, (a + b) / 2, f'{k}\n{int(b - a)}', ha='right', va='center', fontsize=5.3)
    for k, (a, b) in rp.items():
        ax.add_patch(Rectangle((xr - bw, a), bw, b - a, fc=rcol[k], ec='none'))
        ax.text(xr + 0.03, (a + b) / 2, f'{k}\n{int(b - a)}', ha='left', va='center', fontsize=5.3)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(max(lh, rh) + 0.3, -0.3)
    ax.text(xl + bw / 2, max(lh, rh) + 1.6, 'Initial', ha='center', va='top', fontsize=5.8)
    ax.text(xr - bw / 2, max(lh, rh) + 1.6, 'Diagnostic\nendpoint', ha='center', va='top', fontsize=5.8)
    letter(fig, (66, ROW2), 'd')

    # ---------------------------------------------------------------- e: paired 2x2 (ordinary vs diagnostic)
    ax = ax_mm(fig, 144, 55, 32, 36)
    ps = r['review_comparison']['interface_normalization_sensitivity']['paired_summary']
    pf = r['review_comparison']['frozen']['paired_summary']
    # rows = diagnostic outcome, columns = ordinary outcome
    cell = {(0, 0): ('both_pass', 'Both pass'), (0, 1): ('diagnostic_only', 'Diagnostic only'),
            (1, 0): ('ordinary_only', 'Ordinary only'), (1, 1): ('both_fail', 'Both fail')}
    for (i, j), (k, lab) in cell.items():
        v = ps[k]
        ax.add_patch(Rectangle((j, i), 1, 1, fc=SEQ(min(v / 9, 1) * 0.85), ec='white', lw=1.2))
        ax.text(j + 0.5, i + 0.45, str(v), ha='center', va='center', fontsize=8, fontweight='bold',
                color='white' if v >= 5 else '#1A1A1A')
        ax.text(j + 0.5, i + 0.78, f'strict {pf[k]}', ha='center', va='center', fontsize=4.8,
                color='white' if v >= 5 else '#444')
        S.add('e', lab, v, series='normalized scoring', n=10, unit='candidate pairs', source=SRC)
        S.add('e', lab, pf[k], series='strict scoring', n=10, unit='candidate pairs', source=SRC)
    ax.set_xlim(0, 2); ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5], ['Pass', 'Fail']); ax.set_yticks([0.5, 1.5], ['Pass', 'Fail'])
    ax.tick_params(which='both', length=0)
    ax.set_xlabel('Ordinary review'); ax.set_ylabel('Diagnostic review')
    letter(fig, (131, ROW2), 'e')

    # ---------------------------------------------------------------- f: slope chart on the five paired tasks
    ax = ax_mm(fig, 13, 105, 44, 26)
    pt = P[P.task.isin(TASKS[:5])]
    stages = ['initial', 'ordinary', 'diagnostic']
    for g, m in (('F', 'Frontier'), ('mini', 'Mini')):
        q = pt[pt.generator == g]
        vals = [100 * (q.initial / 100).mean(), 100 * q.ordinary.astype(float).mean(), 100 * q.diagnostic.astype(float).mean()]
        ax.plot(range(3), vals, '-' + MK[m], color=COL[m], mfc='white' if m == 'Mini' else COL[m], mec=COL[m],
                ms=3.6, lw=1.1, label='Frontier candidates' if g == 'F' else 'Mini candidates')
        for i, v in enumerate(vals):
            ax.text(i + (0.08 if g == 'mini' else -0.08), v + (-9 if g == 'mini' else 5), f'{v:.0f}', fontsize=5.2,
                    color=COL[m], ha='left' if g == 'mini' else 'right', va='center')
            S.add('f', stages[i], v, series=m, n=5, unit='%', status='computed', source=SRC)
    ax.annotate('', xy=(2.42, 80), xytext=(2.42, 60), arrowprops=dict(arrowstyle='<->', lw=0.6, color='#333', shrinkA=0, shrinkB=0))
    ax.text(2.48, 70, '$\\Gamma$\n20 pp', fontsize=5.3, va='center')
    ax.set_xticks(range(3), ['Initial', 'Ordinary', 'Diagnostic']); clean_cat_axis(ax)
    ax.set_xlim(-0.35, 2.95); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); minor(ax, x=False)
    ax.set_ylabel('Success, 5 tasks (%)')
    ax.legend(loc='lower right', fontsize=5.2, borderaxespad=0.3)
    letter(fig, (3, ROW3), 'f')

    # ---------------------------------------------------------------- g: contrasts with finite missing-cell bounds
    ax = ax_mm(fig, 92, 105, 84, 26)
    zero_line(ax, 'x')
    fb_n = r['review_comparison']['interface_normalization_sensitivity']
    obs = fb_n['observed_complete_task_contrasts']; bnd = fb_n['finite_panel_bounds']
    frac = lambda s: 100 * float(eval(str(s)))
    items = [('delta_ordinary', 'Ordinary: Mini $-$ frontier'), ('delta_diagnostic', 'Diagnostic: Mini $-$ frontier'),
             ('gamma_diagnostic_minus_ordinary', 'Gap closure $\\Gamma$')]
    gam = D.fig_csv('Fig4', 'c'); gam = gam[gam.label == 'Paired tasks'].iloc[0]
    for i, (k, lab) in enumerate(items):
        lo, hi = frac(bnd[k]['lower']), frac(bnd[k]['upper'])
        ax.add_patch(Rectangle((lo, i - 0.22), hi - lo, 0.44, fc='white', ec='#8C8C8C', lw=0.6, hatch='/////'))
        v = frac(obs[k])
        if k.startswith('gamma'):
            ax.plot([gam.lower, gam.upper], [i, i], color=COL['DeepSeek'], lw=1.6, solid_capstyle='butt', zorder=3)
        ax.plot(v, i, 'D', ms=4, mfc=COL['DeepSeek'], mec='white', mew=0.5, zorder=4)
        ax.text(hi + 2, i, f'[{lo:+.1f}, {hi:+.1f}]', va='center', fontsize=5.0, color='#555')
        S.add('g', lab, v, series='5 paired tasks', n=5, unit='pp', status='computed', source=SRC,
              lower=gam.lower if k.startswith('gamma') else np.nan, upper=gam.upper if k.startswith('gamma') else np.nan,
              note='Gamma interval: central 95% conditional task bootstrap' if k.startswith('gamma') else '')
        S.add('g', lab, np.nan, series='8-task finite bounds', lower=lo, upper=hi, n=8, unit='pp', status='computed',
              source=SRC, note=f"{bnd[k]['unobserved_cells']} unobserved cells enumerated")
    ax.set_yticks(range(3), [l for _, l in items]); ax.set_ylim(2.6, -0.6); clean_cat_axis(ax, 'y')
    ax.set_xlim(-70, 115); ax.set_xticks([-50, -25, 0, 25, 50, 75]); minor(ax, y=False)
    ax.set_xlabel('Contrast (pp)')
    hh = [Line2D([], [], marker='D', ls='none', mfc=COL['DeepSeek'], mec='white', ms=4),
          Line2D([], [], color=COL['DeepSeek'], lw=1.6),
          Rectangle((0, 0), 1, 1, fc='white', ec='#8C8C8C', hatch='/////', lw=0.6)]
    ax.legend(hh, ['5 paired tasks', '95% task bootstrap', '8-task finite bounds'], loc='lower center',
              bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.2, borderaxespad=0.1)
    letter(fig, (62, ROW3), 'g')
    return fig, S, {}
