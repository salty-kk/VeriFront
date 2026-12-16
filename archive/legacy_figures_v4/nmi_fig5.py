# 原始 V4.1 绘图代码，按原样保留（仅删去作者内部内容）。依赖的 nmi_data.py、V4.1 版 nmi_style.py、
# 调用 build() 的驱动脚本和原始结果文件均不在本包中，因此当前不能运行；详见同目录 README.md。
"""Fig. 5 - Numerical and semantic conditions for scientific repair."""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from nmi_style import *
from matplotlib.ticker import NullFormatter, FixedLocator
import nmi_data as D

TOL = 0.01
OG = 'oggm_precision_recovery_20261120/results.json'
GY = 'repair_method_revision_20261120/geyser.json'
ST = 'stenner_direction_20261120/results.json'
DH = 'delegation_headroom_20261120/results.json'


def build():
    S = Source('Fig5')
    fig = new_fig(110)

    # ------------------------------------------------------------- a: NSW recovery routes (charge vs endpoint)
    ax = ax_mm(fig, 30, 9, 34, 34)
    paths = D.load_json(DH)['nsw_mini_recorded_paths']
    order = [('check_then_f_ordinary', 'Ordinary review'), ('check_then_f_diagnostic', 'Diagnostic review'),
             ('direct_deterministic_patch', 'Direct patch'), ('skip_model_complete_tool', 'Complete tool')]
    for i, (k, lab) in enumerate(order):
        p = dict(paths[k]); p['policy_CA'] = float(p['policy_CA']); p['Y'] = int(p['Y']); ok = p['Y'] == 1
        ax.plot([0, p['policy_CA']], [i, i], color='#8C8C8C', lw=1.0, zorder=1)
        if k == 'skip_model_complete_tool':
            # reference route: recomputes the endpoint without using the Mini candidate
            ax.plot(p['policy_CA'], i, 'D', ms=4.0, mfc='white', mec='#555555', mew=0.9, zorder=3)
        else:
            ax.plot(p['policy_CA'], i, 'o', ms=4.4, mfc=COL['Qwen'] if ok else 'white',
                    mec=COL['Qwen'] if ok else COL['Mini'], mew=0.9, zorder=3)
        if not ok:
            ax.plot(p['policy_CA'], i, 'x', ms=3, color=COL['Mini'], mew=0.8, zorder=4)
        ax.text(p['policy_CA'] + 0.008, i - 0.32, f"{p['model_requests']} req.", fontsize=5.0, color='#444', va='center')
        S.add('a', lab, p['policy_CA'], series='recorded model charge', n=p['model_requests'], unit='CA',
              source=DH, note=f"endpoint Y={p['Y']}; model requests={p['model_requests']}"
              + ('; reference route that recomputes the endpoint without using the Mini candidate; tool development cost not included'
                 if lab.startswith('Complete') else '; route starts from the same Mini candidate; requests include candidate generation'))
    ax.axhline(2.5, color='#8C8C8C', lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax.text(0.185, 2.5, 'repairs of the Mini candidate \u2191\nreference, no candidate \u2193', fontsize=4.4,
            color='#666', ha='right', va='center', linespacing=1.6)
    ax.set_yticks(range(4), ['Ordinary review', 'Diagnostic review', 'Direct patch', 'Complete tool\n(reference)'])
    ax.set_ylim(3.6, -0.6); clean_cat_axis(ax, 'y')
    ax.set_xlim(-0.01, 0.19); ax.set_xticks([0, 0.05, 0.10, 0.15]); minor(ax, y=False)
    ax.set_xlabel('Recorded model charge (CA)')
    ax.legend([Line2D([], [], marker='o', ls='none', mfc=COL['Qwen'], mec=COL['Qwen'], ms=4),
               Line2D([], [], marker='o', ls='none', mfc='white', mec=COL['Mini'], ms=4),
               Line2D([], [], marker='D', ls='none', mfc='white', mec='#555555', ms=3.6)],
              ['Passed', 'Failed', 'Reference passed'], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3,
              borderaxespad=0.1, handletextpad=0.1)
    letter(fig, ax, 'a', dx=-27)

    # ------------------------------------------------------------- b: precision bound vs measured error
    ax = ax_mm(fig, 82, 9, 30, 34)
    pb = D.fig_csv('Fig5', 'b')
    ax.axhline(TOL, color=COL['Mini'], lw=0.7, ls=(0, (4, 2)))
    ax.text(1.45, TOL * 1.8, '0.01 tolerance', fontsize=5.0, color=COL['Mini'], ha='right', va='bottom')
    for i, lab in enumerate(['Annual rate', 'Rounded rate']):
        b = pb[(pb.label == lab) & (pb.series == 'Bound')].value.iloc[0]
        m = pb[(pb.label == lab) & (pb.series == 'Measured error')].value.iloc[0]
        ax.plot([i - 0.12], [b], '_', ms=10, mew=1.3, color='#000', zorder=3, label='Analytical bound' if i == 0 else None)
        ax.plot([i + 0.12], [m], 'D', ms=3.6, mfc=COL['DeepSeek'], mec=COL['DeepSeek'], zorder=3, label='Measured max. error' if i == 0 else None)
        ax.text(i + 0.22, m, f'{m:.2e}'.replace('e-0', 'e\u2212').replace('e+00', ''), fontsize=5.0, va='center')
        S.add('b', lab, b, series='bound', unit='mm w.e. per year', source=OG)
        S.add('b', lab, m, series='measured max error', unit='mm w.e. per year', source=OG)
    ax.set_yscale('log'); ax.set_ylim(1e-9, 1e2); ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax.set_xticks([0, 1], ['Annualized\nrate', 'Rounded\nraw rate']); clean_cat_axis(ax); ax.set_xlim(-0.5, 1.6)
    ax.set_ylabel('Error (mm w.e. yr$^{-1}$)')
    ax.legend(loc='upper left', fontsize=5.1, borderaxespad=0.3, handletextpad=0.3)
    letter(fig, ax, 'b', dx=-12)

    # ------------------------------------------------------------- c: accuracy-runtime for all 24 executions
    ax = ax_mm(fig, 130, 9, 46, 34)
    og = D.load_json(OG)
    cfg = {('substitute_informative', 'complete'): ('Annual: full OGGM', '#404040', 'o'),
           ('substitute_informative', 'direct_convert'): ('Annual: direct convert', COL['ochre'], 's'),
           ('substitute_informative', 'precision_gate'): ('Annual: precision gate', COL['DeepSeek'], 'D'),
           ('substitute_placebo', 'complete'): ('Rounded: full OGGM', '#404040', 'o'),
           ('substitute_placebo', 'direct_convert'): ('Rounded: direct convert', COL['ochre'], 's'),
           ('substitute_placebo', 'precision_gate'): ('Rounded: precision gate', COL['DeepSeek'], 'D'),
           ('both', 'exact_task_cache'): ('Joint: exact cache', COL['purple'], '^'),
           ('both', 'precision_batch'): ('Joint: precision batch', COL['teal'], 'v')}
    floor = 1e-12
    ax.axhline(TOL, color=COL['Mini'], lw=0.7, ls=(0, (4, 2)))
    ax.axhspan(TOL, 100, color='#F4E3E1', zorder=0, lw=0)
    seen = set()
    for r in og['records']:
        lab, c, mk = cfg[(r['candidate'], r['policy'])]
        e = r['private_endpoint'][0]['max_abs_mb_error_mmwe_per_year']
        ok = r['private_endpoint'][0]['numeric_success'] == 1
        rounded = r['candidate'] == 'substitute_placebo'
        ax.plot(r['isolated_execution_seconds'], max(e, floor), mk, ms=3.6, mec=c,
                mfc='white' if rounded else c, mew=0.8, ls='none', zorder=3,
                label=None)
        S.add('c', lab, e, series=f"repeat {r['repetition']}", x=r['isolated_execution_seconds'],
              unit='mm w.e. per year', source=OG, note=f"numeric success={ok}; decision={r['decision']}; zero plotted at 1e-12")
    hh = [Line2D([], [], marker='o', ls='none', mfc='#404040', mec='#404040', ms=3.4),
          Line2D([], [], marker='s', ls='none', mfc=COL['ochre'], mec=COL['ochre'], ms=3.4),
          Line2D([], [], marker='D', ls='none', mfc=COL['DeepSeek'], mec=COL['DeepSeek'], ms=3.4),
          Line2D([], [], marker='^', ls='none', mfc=COL['purple'], mec=COL['purple'], ms=3.4),
          Line2D([], [], marker='v', ls='none', mfc=COL['teal'], mec=COL['teal'], ms=3.4),
          Line2D([], [], marker='o', ls='none', mfc='white', mec='#404040', ms=3.4)]
    ax.legend(hh, ['Full OGGM', 'Direct convert', 'Precision gate', 'Exact cache', 'Precision batch',
                   'Open: rounded output'], loc='center right', fontsize=4.9, borderaxespad=0.3, labelspacing=0.2,
              handletextpad=0.1)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.5, 8); ax.set_ylim(3e-13, 30)
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5])); ax.set_xticklabels(['0.5', '1', '2', '5'])
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticklabels(['0', '10$^{-9}$', '10$^{-6}$', '10$^{-3}$', '1'])
    ax.set_xlabel('Isolated execution time (s)'); ax.set_ylabel('Max. error (mm w.e. yr$^{-1}$)')
    ax.text(1.3, 1.3, 'fails endpoint', fontsize=5.0, color=COL['Mini'], va='bottom')
    letter(fig, ax, 'c')

    # ------------------------------------------------------------- d: geyser correlation by source condition
    ax = ax_mm(fig, 14, 62, 40, 34)
    gd = D.fig_csv('Fig5', 'd')
    conds = ['Original', 'Old help', 'New help', 'Applicable', 'Full tool']
    zero_line(ax, 'y')
    for m, off in (('Mini', -0.07), ('Frontier', 0.07)):
        g = gd[gd.series == m].set_index('label').loc[conds]
        ax.plot(np.arange(5) + off, g.value, '-' + ('s' if m == 'Mini' else 'o'), color=COL[m], lw=1.0, ms=3.6,
                mfc='white' if m == 'Mini' else COL[m], mec=COL[m], label=('Mini output' if m == 'Mini' else 'Frontier output'))
        for c in conds:
            S.add('d', c, g.loc[c, 'value'], series=m, n=g.loc[c, 'n'], unit='Pearson r', source=GY,
                  note='reference condition: complete calculation that does not use the saved output' if c == 'Full tool' else '')
    ax.axvline(3.5, color='#8C8C8C', lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax.set_xticks(range(5), ['Original', 'Old\ndocs', 'New\ndocs', 'Applic.\ncorrection', 'Complete\ntool (ref.)'], fontsize=5.4)
    clean_cat_axis(ax); ax.set_xlim(-0.4, 4.4); ax.set_ylim(-1, 1.15); ax.set_yticks([-1, -0.5, 0, 0.5, 1]); minor(ax, x=False)
    ax.set_ylabel('MASS geyser correlation $r$')
    ax.legend(loc='lower right', borderaxespad=0.3)
    letter(fig, ax, 'd')

    # ------------------------------------------------------------- e: geyser alignment - slope vs RMSE
    ax = ax_mm(fig, 70, 62, 32, 34)
    ep = D.load_json(GY)['scientific_endpoint']['mini_scientific_error']
    pts = [('MASS, old alignment', ep['as_generated']['artifact']['mass'], COL['Mini'], 's'),
           ('MASS, corrected', ep['use_applicable_publisher_correction']['artifact']['mass'], COL['DeepSeek'], 'o'),
           ('faithful reference', ep['use_applicable_publisher_correction']['artifact']['faithful'], '#404040', 'D')]
    zero_line(ax, 'x')
    for lab, q, c, mk in pts:
        n = q.get('n', 299 if 'old' in lab else None)
        ax.plot(q['slope'], q['rmse'], mk, ms=4.4, mfc=c, mec=c)
        rr = q.get('r', -0.6446230060477824 if 'old' in lab else np.nan)
        S.add('e', lab, q['rmse'], series='waiting-time RMSE', x=q['slope'], unit='min', source=GY,
              note=f'slope={q["slope"]:.4f}; r={rr:.4f}')
    ax.text(-11.3, 10.0, 'old alignment\n$r$ = \u22120.645', fontsize=5.0, color=COL['Mini'], ha='left', va='top')
    ax.annotate('corrected\n$r$ = 0.888', (10.78, 6.37), xytext=(2.0, 9.2), fontsize=5.0, color=COL['DeepSeek'],
                arrowprops=dict(arrowstyle='-', lw=0.4, color=COL['DeepSeek']))
    ax.annotate('faithful\n$r$ = 0.901', (10.73, 5.89), xytext=(1.0, 5.0), fontsize=5.0, color='#404040',
                arrowprops=dict(arrowstyle='-', lw=0.4, color='#404040'))
    ax.set_xlim(-12, 15); ax.set_ylim(4.5, 12); ax.set_xticks([-10, -5, 0, 5, 10]); ax.set_yticks([5, 7, 9, 11]); minor(ax)
    ax.set_xlabel('Regression slope (min per min)'); ax.set_ylabel('Waiting-time RMSE (min)')
    letter(fig, ax, 'e')

    # ------------------------------------------------------------- f: unresolved monetary-policy directions
    ax = ax_mm(fig, 120, 62, 27, 34)
    sd = D.fig_csv('Fig5', 'e')
    zero_line(ax, 'x')
    cmk = {'Completion 1': ('o', COL['DeepSeek']), 'Completion 2': ('s', COL['Mini']),
           'Completion 3': ('^', COL['Qwen']), 'Completion 4': ('D', COL['purple'])}
    for i, lab in enumerate(['tightening', 'easing']):
        g = sd[sd.label == lab]; rg = g[g.series == 'Range'].iloc[0]
        ax.add_patch(Rectangle((rg.lower, i - 0.16), rg.upper - rg.lower, 0.32, fc='#E6E6E6', ec='#9A9A9A', lw=0.5))
        S.add('f', lab, rg.value, series='finite completion range', lower=rg.lower, upper=rg.upper, n=4, unit='% GDP',
              status='computed', source=ST)
        for k, (mk, c) in cmk.items():
            q = g[g.series == k].iloc[0]
            ax.plot(q.value, i + (int(k[-1]) - 2.5) * 0.1, mk, ms=3.4, mfc=c, mec='white', mew=0.4,
                    label=k.replace('Completion ', 'Completion ') if i == 0 else None)
            S.add('f', lab, q.value, series=k, unit='% GDP', source=ST)
    ax.set_yticks([0, 1], ['Tightening', 'Easing']); ax.set_ylim(1.6, -0.6); clean_cat_axis(ax, 'y')
    ax.set_xlim(-1.15, 0.3); ax.set_xticks([-1, -0.5, 0]); minor(ax, y=False)
    ax.set_xlabel('Study-weighted GDP effect (%)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.0, borderaxespad=0.1,
              handletextpad=0.1, columnspacing=0.5)
    letter(fig, ax, 'f', dx=-15)

    # ------------------------------------------------------------- g: archive reproduction error
    ax = ax_mm(fig, 163, 62, 13, 34)
    st = D.load_json(ST)['archived_values_independently_linked']
    errs = np.array([max(x['abs_error'], 1e-20) for x in st])
    xs = np.zeros(len(errs)) + np.linspace(-0.18, 0.18, len(errs))
    ax.scatter(xs, errs, s=10, marker='o', facecolors=COL['DeepSeek'], edgecolors='white', lw=0.4, zorder=3)
    for x in st:
        S.add('g', f"{x['key']} model {x['model_id']} {x['outcome_var']} month {x['period.month']}", x['abs_error'],
              series='|digitized - archived|', unit='native units', source=ST)
    ax.axhline(np.finfo(float).eps, color='#9A9A9A', lw=0.5, ls=':')
    ax.text(0.45, np.finfo(float).eps * 2, 'machine\n$\\epsilon$', fontsize=4.8, color='#666', ha='right', va='bottom')
    ax.set_yscale('log'); ax.set_ylim(1e-19, 1e-2); ax.set_yticks([1e-18, 1e-14, 1e-10, 1e-6, 1e-2])
    ax.set_xlim(-0.5, 0.5); ax.set_xticks([0], ['8 values']); clean_cat_axis(ax)
    ax.set_ylabel('Absolute reproduction error')
    letter(fig, ax, 'g', dx=-13)
    return fig, S, {}
