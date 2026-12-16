"""Shared style for VeriFront figures (reconstructed to match the original manuscript figures).

Fonts: Liberation Sans (metric-compatible with Arial); 5-6 pt labels; 0.6 pt axes; bold lowercase panel letters.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import AutoMinorLocator

MM = 1 / 25.4
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
    'font.size': 6.0, 'axes.labelsize': 6.0, 'axes.titlesize': 6.0,
    'xtick.labelsize': 5.6, 'ytick.labelsize': 5.6, 'legend.fontsize': 5.2,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.minor.size': 1.2, 'ytick.minor.size': 1.2,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.labelpad': 2.0, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5,
    'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.handletextpad': 0.4,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': True,
    'savefig.dpi': 600, 'lines.linewidth': 0.9,
})

COL = {
    'Frontier': '#000000', 'Mini': '#B4463C', 'DeepSeek': '#2F5F8F', 'ochre': '#B8892B', 'purple': '#76609A',
    'teal': '#3C8C8C', 'green': '#4E8A5A', 'navy': '#1D3A5A', 'lightblue': '#8FA9C4', 'grey': '#8C8C8C',
    'lightgrey': '#D9D9D9', 'dark': '#1A1A1A', 'Correct': '#4E8A5A', 'Wrong': '#B4463C', 'Withheld': '#B8892B',
}
DIV = LinearSegmentedColormap.from_list('div', ['#8E2F28', '#C7655A', '#F4DEDB', '#FFFFFF', '#DFE8F1', '#7CA1C4', '#1D3A5A'])


def new_fig(height_mm, width_mm=180):
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def ax_mm(fig, x, y, w, h):
    """Axes placed in millimetres from the top-left corner of the figure."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def letter(fig, ax, s, dx=-10, dy=-3.5):
    W, H = fig.get_size_inches() / MM
    bb = ax.get_position()
    fig.text(bb.x0 + dx / W, bb.y1 - dy / H, s, fontsize=8, fontweight='bold', va='bottom', ha='left')


def despine(ax, keep=('left', 'bottom')):
    for s in ('left', 'right', 'top', 'bottom'):
        ax.spines[s].set_visible(s in keep)


def minor(ax, x=True, y=True):
    if x and ax.get_xscale() == 'linear':
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if y and ax.get_yscale() == 'linear':
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def zero_line(ax, axis='y', v=0):
    if axis == 'y':
        ax.axhline(v, color='#9A9A9A', lw=0.6, ls=(0, (3, 2)), zorder=0)
    else:
        ax.axvline(v, color='#9A9A9A', lw=0.6, ls=(0, (3, 2)), zorder=0)


def clean_cat_axis(ax, axis='y'):
    if axis == 'y':
        ax.tick_params(axis='y', which='both', length=0)
    else:
        ax.tick_params(axis='x', which='both', length=0)


def pm(v, fmt='{:+.1f}'):
    return fmt.format(v).replace('-', '\u2212')


class Source:
    """Collects tidy Source Data rows in the format used by the manuscript Source Data files."""

    def __init__(self, fig):
        self.fig, self.rows = fig, []

    def add(self, panel, label, value, series='', x=np.nan, lower=np.nan, upper=np.nan, n=np.nan, unit='',
            status='computed', note=''):
        self.rows.append(dict(figure=self.fig, panel=panel, label=label, series=series, x=x, value=value,
                              lower=lower, upper=upper, n=n, unit=unit, status=status, note=note))

    def save(self, path):
        pd.DataFrame(self.rows).to_csv(path, index=False, encoding='utf-8-sig')


def save(fig, stem):
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=600 if ext == 'png' else None)
    plt.close(fig)


def letter_at(fig, x_mm, y_mm, s):
    W, H = fig.get_size_inches() / MM
    fig.text(x_mm / W, 1 - y_mm / H, s, fontsize=8, fontweight='bold', va='top', ha='left')
