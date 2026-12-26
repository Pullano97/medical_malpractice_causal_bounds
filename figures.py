"""Generate the seven manuscript figures from the numerical and clinical outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter
from matplotlib import rcParams
from inference import km
OUT = Path(__file__).resolve().parent / 'results'


@matplotlib.rc_context()
def figures_1_to_3():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'mathtext.fontset': 'stix', 'savefig.dpi': 450, 'axes.linewidth': 0.8})
    blue, rust, green, gray = ('#28698a', '#a85136', '#39776c', '#52616c')

    def attribution():
        fig, ax = plt.subplots(figsize=(8, 4.65))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
        ax.set(xlim=(0, 10), ylim=(0, 6))
        ax.axis('off')

        def box(x, y, w, h, title, sub='', edge=gray, face='white'):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.025,rounding_size=0.06', edgecolor=edge, facecolor=face, lw=1))
            ax.text(x + w / 2, y + h * (0.62 if sub else 0.5), title, ha='center', va='center', color='#203847', fontsize=10)
            if sub:
                ax.text(x + w / 2, y + h * 0.28, sub, ha='center', va='center', color='#203847', fontsize=8.5)

        def arrow(a, b, color=gray):
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=10, lw=1, color=color, shrinkA=0, shrinkB=0))
        box(2.4, 5.08, 5.2, 0.72, 'Alleged diagnostic or therapeutic breach')
        box(2.4, 4.05, 5.2, 0.8, 'Case-specific causal assessment', 'Clinical and scientific evidence')
        arrow((5, 5.08), (5, 4.85))
        for x, color, face, title, sub, outcome, detail in [(0.2, blue, '#eff4f7', 'Attribution of earlier death', '$D>0$; extent of loss: $D\\geq d$', 'Premature death', 'Life-shortening established'), (5.2, green, '#eff5f3', 'Attribution of a lost opportunity', 'Uncertain favourable outcome', 'Loss of chance', 'Serious, concrete opportunity')]:
            box(x, 2.77, 4.6, 0.9, title, sub, color, face)
            box(x, 1.65, 4.6, 0.9, outcome, detail, color, face)
            cx = x + 2.3
            ax.plot([5, 5, cx], [4.05, 3.87, 3.87], color=gray, lw=1)
            arrow((cx, 3.87), (cx, 3.67), color)
            arrow((cx, 2.77), (cx, 2.55), color)
            edge = x + 0.68 if x < 1 else x + 3.92
            endpoint = 2.4 if x < 1 else 7.6
            ax.plot([edge, edge, endpoint], [1.65, 0.88, 0.88], color=color, lw=1)
            arrow((endpoint, 0.88), (endpoint, 0.75), color)
        ax.plot([2.5, 2.5, 7.5, 7.5], [1.6, 1.45, 1.45, 1.6], ls='--', color=gray, lw=0.8)
        ax.text(5, 1.19, 'Exceptional coexistence: distinct, non-overlapping losses', ha='center', va='center', fontsize=8.5, color=gray)
        box(0.95, 0.03, 8.1, 0.72, 'Legal consequences and assessment of damages')
        fig.savefig(OUT / 'causal_attribution.png', bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)

    def couplings():
        v = np.array([6, 12, 18, 24])
        a = np.array([18, 24, 30, 36])
        b = np.array([36, 24, 18, 30])
        assert np.array_equal(np.sort(a), np.sort(b)) and np.all(a >= v) and np.all(b >= v)
        assert np.mean(a - v) == np.mean(b - v) == 12
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
        fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.26, wspace=0.4)
        ax = axes[0]
        for times, color, ls, label in [(v, rust, '--', '$S_R(t)$'), (a, blue, '-', '$S_C(t)$')]:
            ax.step(np.r_[0, np.sort(times), 42], np.r_[1, 1 - np.arange(1, 5) / 4, 0], where='post', color=color, ls=ls, lw=1.6, label=label)
        ax.set(xlim=(0, 42), ylim=(-0.03, 1.05), xticks=[0, 12, 24, 36], yticks=[0, 0.25, 0.5, 0.75, 1], xlabel='Time (months)', ylabel='Survival probability')
        ax.set_title('(a) Common marginals', loc='left')
        ax.legend(frameon=False)
        ax.grid(axis='y', alpha=0.15)
        for ax, vals, label in zip(axes[1:], [a, b], ['(b) Coupling A', '(c) Coupling B']):
            ax.plot([0, 40], [0, 40], ls='--', color=gray, lw=1)
            ax.plot([0, 34], [6, 40], ls=':', color=blue, lw=1)
            ax.axvline(18, color='.5', ls='-.', lw=0.8)
            ax.scatter(v, vals, s=26, color=blue, zorder=3)
            ax.scatter([18], vals[v == 18], s=86, facecolors='none', edgecolors=rust, lw=1.4, zorder=4)
            q = int(vals[v == 18][0] - 18 >= 6)
            ax.text(39, 3, '$Q(6\\mid\\{18\\})=' + str(q) + '$', ha='right', va='bottom')
            ax.set(xlim=(0, 40), ylim=(0, 40), xticks=[0, 12, 24, 36], yticks=[0, 12, 24, 36], xlabel='$T_R$ (months)', ylabel='$T_C$ (months)')
            ax.set_aspect('equal')
            ax.set_title(label, loc='left')
        for ax in axes:
            ax.spines[['top', 'right']].set_visible(False)
        fig.legend(handles=[Line2D([0], [0], color=gray, ls='--', label='$D=0$'), Line2D([0], [0], color=blue, ls=':', label='$D=6$ months'), Line2D([0], [0], marker='o', color=rust, mfc='none', ls='', label='$T_R=18$ months')], loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.65, 0.02))
        fig.savefig(OUT / 'survival_couplings.png', bbox_inches='tight', pad_inches=0.06)
        plt.close(fig)

    def geometry():
        fig, axes = plt.subplots(1, 2, figsize=(8, 4.8))
        fig.subplots_adjust(left=0.09, right=0.98, top=0.89, bottom=0.25, wspace=0.3)
        harm, inner, boundary, diag = ('#e6b6a8', '#aecbd3', '#ebcc82', '#e3e7ea')
        ax = axes[0]
        t = np.linspace(0, 12, 301)
        ax.fill_between(t, 0, t, color=harm)
        ax.fill_between([3, 7], [5.5, 9.5], [12, 12], color=inner)
        ax.text(9.2, 2, '$H$', color=rust, fontsize=15)
        ax.text(4.5, 10.6, '$E_d$', color=blue, fontsize=15)
        ax.text(9.3, 9.4, '$u=v$', rotation=45, color=gray)
        ax.text(3.2, 6, '$u=v+d$', rotation=45, color=blue)
        ax = axes[1]
        for j in range(12):
            for i in range(12):
                c = 'white'
                hatch = None
                if i < j:
                    c = harm
                elif i == j:
                    c = diag
                    hatch = '///'
                if 3 <= j < 7:
                    if i - (j + 1) >= 2.5:
                        c = inner
                    elif i + 1 - j > 2.5:
                        c = boundary
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=c, edgecolor='#c4cbd0', lw=0.4, hatch=hatch))
        for ax, title in zip(axes, ['(a) Continuous support', '(b) Finite projection']):
            ax.plot([0, 12], [0, 12], color=gray, lw=1.1)
            ax.plot([3, 7], [5.5, 9.5], ls='--', color=blue, lw=1.1)
            for q in [3, 7]:
                ax.axvline(q, color=gray, ls=':', lw=0.9)
            ax.set(xlim=(0, 12), ylim=(0, 12), xticks=[0, 3, 7, 12], yticks=[0, 3, 6, 9, 12], xlabel='Observed survival $v$', ylabel='Counterfactual survival $u$')
            ax.set_aspect('equal')
            ax.set_title(title, loc='left')
        fig.legend(handles=[Patch(facecolor=harm, label='Negative effect'), Patch(facecolor=diag, hatch='///', edgecolor='#c4cbd0', label='Diagonal capacity'), Patch(facecolor=inner, label='Inner event $E_d^-$'), Patch(facecolor=boundary, label='Boundary cells')], loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.52, 0.04))
        fig.savefig(OUT / 'transport_geometry.png', bbox_inches='tight', pad_inches=0.06)
        plt.close(fig)

    attribution()
    couplings()
    geometry()


@matplotlib.rc_context()
def figure_4():
    with np.load(OUT / 'monotonicity_sensitivity.npz') as data:
        gs, base, restricted = (data[key] for key in ('gs', 'base', 'restricted'))
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.facecolor': 'white', 'mathtext.fontset': 'dejavuserif'})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.9, 3.55), gridspec_kw={'width_ratios': [1.08, 1.0]}, layout='constrained')
    blue = '#28577e'
    orange = '#a64c27'
    grey = '#777777'
    ax.fill_between(gs, base[:, 0], base[:, 1], color=blue, alpha=0.105)
    ax.plot(gs, base[:, 1], color=blue, lw=1.6, label='$U$ (both cases)')
    ax.plot(gs, base[:, 0], color=blue, lw=1.9, ls='--', label='$L$, $\\varepsilon_L=1$')
    ax.plot(gs, restricted[:, 0], color=orange, lw=1.9, label='$L$, $\\varepsilon_L=0.03$')
    ax.axhline(0.5, color=grey, ls=':', lw=1.0)
    ax.scatter([0.09], [0.5], s=22, color=blue, zorder=4)
    ax.set(xlim=(0, 0.3), ylim=(0, 1.03), xlabel='Global violation budget $\\varepsilon_G$', ylabel='Conditional probability bounds')
    ax.set_xticks(np.arange(0, 0.301, 0.06))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(loc='lower left', frameon=False, fontsize=8.3, handlelength=2.7)
    ax.set_title('(a) Identification bounds', loc='left', fontweight='normal', pad=8)
    gg, ll = np.meshgrid(np.linspace(0, 0.3, 301), np.linspace(0, 1, 301))
    zz = np.maximum(0, 0.8 - np.minimum(gg / 0.3, ll))
    im = bx.pcolormesh(gg, ll, zz, vmin=0, vmax=0.8, cmap='viridis', shading='auto', rasterized=True)
    bx.plot([0.09, 0.09, 0.3], [1, 0.3, 0.3], color='white', lw=1.5, ls='--')
    bx.plot([0, 0.3], [0.03, 0.03], color='#e4a77b', lw=1.2)
    bx.scatter([0.09], [0.3], s=16, facecolor='white', edgecolor='#1c3445', linewidth=0.6, zorder=5)
    bx.set(xlim=(0, 0.3), ylim=(0, 1), xlabel='Global violation budget $\\varepsilon_G$', ylabel='Local violation budget $\\varepsilon_L$')
    bx.set_xticks(np.arange(0, 0.301, 0.06))
    bx.set_yticks(np.arange(0, 1.01, 0.2))
    bx.xaxis.set_major_formatter(PercentFormatter(1, 0))
    bx.yaxis.set_major_formatter(PercentFormatter(1, 0))
    bx.set_title('(b) Lower-bound surface', loc='left', fontweight='normal', pad=8)
    cb = fig.colorbar(im, ax=bx, shrink=0.94, pad=0.025)
    cb.set_label('Lower bound $L$')
    cb.set_ticks(np.arange(0, 0.81, 0.2))
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    cb.outline.set_linewidth(0.5)
    for a in (ax, bx):
        a.tick_params(direction='out', length=3, width=0.7)
        a.spines['left'].set_linewidth(0.7)
        a.spines['bottom'].set_linewidth(0.7)
    (Path(__file__).resolve().parent / 'results').mkdir(exist_ok=True)
    out = Path(__file__).resolve().parent / 'results' / 'monotonicity_sensitivity.png'
    fig.savefig(out, dpi=450, bbox_inches='tight', pad_inches=0.05)
    print(out)

    plt.close(fig)


@matplotlib.rc_context()
def figures_5_and_6():
    p = out = OUT
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 9, 'axes.titlesize': 10, 'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.linewidth': 0.8, 'savefig.dpi': 450})
    blue = '#245779'
    orange = '#a65a32'
    green = '#24786e'
    gray = '#575f68'
    conv = pd.read_csv(p / 'continuous_bounds.csv').query('d==5.5 and eps_global==0.03').sort_values('mesh', ascending=False)
    stress = pd.read_csv(p / 'stress_censoring.csv')
    stress600 = stress.query('n==600').groupby('method').agg(L=('L', 'mean'), U=('U', 'mean'), false=('false_robust_positive', 'mean'))
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8), layout='constrained', gridspec_kw={'width_ratios': [1.05, 1]})
    ax = axs[0]
    x = np.arange(len(conv))
    lo = conv.L_lower.to_numpy()
    hi = conv.L_upper.to_numpy()
    ul = conv.U_lower.to_numpy()
    uu = conv.U_upper.to_numpy()
    ax.fill_between(x, lo, hi, color=blue, alpha=0.16)
    ax.plot(x, lo, 'o-', color=blue, lw=1.5, ms=4, label='$\\ell_h^-$')
    ax.plot(x, hi, 's--', color=blue, lw=1.4, ms=3.5, label='$\\ell_h^+$')
    ax.plot(x, (ul + uu) / 2, 'D-', color=orange, lw=1.4, ms=3.5, label='$u_h^-=u_h^+$ (numeric)')
    ax.set_xticks(x, ['1', '1/2', '1/4', '1/8', '1/16', '1/32'])
    ax.set_ylim(-0.03, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel('Mesh size $h$ (months)')
    ax.set_ylabel('Identification bound')
    ax.set_title('(a) Grid refinement', loc='left', fontweight='bold')
    ax.grid(axis='y', alpha=0.18)
    ax.legend(loc='lower right', frameon=False, ncol=1)
    ax.text(0.02, 0.98, '$d=5.5$, $\\varepsilon_G=0.03$', transform=ax.transAxes, va='top', fontsize=8)
    ax = axs[1]
    names = ['KM_plugin', 'KM_bootstrap', 'DKW']
    labels = ['KM plug-in', 'KM bootstrap', 'DKW']
    cols = [gray, orange, green]
    for i, (k, c) in enumerate(zip(names, cols)):
        row = stress600.loc[k]
        ax.hlines(i, row.L, row.U, color=c, lw=3)
        ax.plot([row.L, row.U], [i, i], 'o', color=c, ms=4.5)
        ax.text(0.02, i + 0.26, f"False robust conclusions: {row['false']:.0%}", fontsize=7.6, color=c, va='center')
    ax.axvline(0, color='black', ls=':', lw=1, label='True bound')
    ax.axvline(0.5, color='0.5', ls='--', lw=1, label='$q=0.5$')
    ax.set_yticks(range(3), labels)
    ax.set_ylim(2.6, -0.55)
    ax.set_xlim(-0.025, 1.025)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel('Mean lower and upper bounds')
    ax.set_title('(b) Informative censoring', loc='left', fontweight='bold')
    ax.grid(axis='x', alpha=0.15)
    ax.legend(loc='lower right', frameon=False, fontsize=7.5)
    ax.text(0.98, 0.98, '$n=600$ per arm', transform=ax.transAxes, ha='right', va='top', fontsize=8)
    fig.savefig(out / 'statistical_performance.png', bbox_inches='tight', pad_inches=0.07)
    plt.close(fig)
    D = pd.read_csv(p / 'checkmate057_reconstructed.csv')
    risk = pd.read_csv(p / 'at_risk_audit.csv')
    rho = pd.read_csv(p / 'reconstruction_sensitivity.csv').query('eps==0.1')
    fig = plt.figure(figsize=(8.4, 4.1), layout='constrained')
    sub = fig.subfigures(1, 2, width_ratios=[1.15, 1])
    gs = sub[0].add_gridspec(2, 1, height_ratios=[4.3, 1], hspace=0.05)
    ax = sub[0].add_subplot(gs[0])
    axr = sub[0].add_subplot(gs[1], sharex=ax)
    axr.axis('off')
    for arm, col, ls in [('nivolumab', blue, '-'), ('docetaxel', orange, '--')]:
        s = D[D.arm == arm]
        tt = np.unique(s.time.to_numpy())
        surv = 1 - km(s.time, s.event, tt)
        ax.step(np.r_[0, tt], np.r_[1, surv], where='post', color=col, ls=ls, lw=1.5, label=f'{arm.capitalize()} ($n={len(s)}$)')
        ct = s.loc[s.event == 0, 'time'].to_numpy()
        ax.plot(ct, 1 - km(s.time, s.event, ct), ls='none', marker='|', ms=3, mew=0.6, color=col, alpha=0.65)
        print(arm, 'events', s.event.sum(), 'median', tt[np.flatnonzero(surv <= 0.5)[0]], 'S12', 1 - km(s.time, s.event, np.array([12]))[0])
        for t in [0, 6, 12, 18, 24]:
            r = risk[(risk.arm == arm) & (risk.month == t)].iloc[0]
            axr.text(t, 0.58 if arm == 'nivolumab' else 0.17, str(r.reconstructed_at_risk), color=col, ha='center', va='center', fontsize=8, transform=axr.get_xaxis_transform())
    axr.text(0, 0.98, 'Number at risk (reconstructed)', transform=axr.transAxes, va='top', fontsize=8)
    ax.set_xlim(-0.5, 27)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_ylabel('Overall survival')
    ax.set_xlabel('Months from randomization')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title('(a) CheckMate 057', loc='left', fontweight='bold')
    ax.legend(frameon=False, loc='upper right')
    ax.grid(axis='y', alpha=0.15)
    ax = sub[1].subplots()
    for method, col, marker, label in [('nominal', blue, 'o', 'Plug-in'), ('bootstrap', orange, 's', 'Bootstrap')]:
        r = rho[rho.method == method].sort_values('rho')
        ax.plot(r.rho, r.U, color=col, marker=marker, ms=4, lw=1.5, label=label)
    ax.axhline(0.5, color='0.5', ls='--', lw=1)
    ax.set_xlim(-0.003, 0.103)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel('Assumed reconstruction error $\\rho$')
    ax.set_ylabel('Upper identification bound')
    ax.set_title('(b) Reconstruction sensitivity', loc='left', fontweight='bold')
    ax.grid(axis='y', alpha=0.18)
    ax.legend(loc='lower right', frameon=False)
    ax.text(0.03, 0.97, '$I=(0,12]$, $d=12$ months' + '\n' + '$\\varepsilon_G=0.10$, $\\varepsilon_L=1$', transform=ax.transAxes, va='top', fontsize=8)
    fig.savefig(out / 'oncology_survival.png', bbox_inches='tight', pad_inches=0.07)
    plt.close(fig)


@matplotlib.rc_context()
def figure_7():
    rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'savefig.facecolor': 'white', 'mathtext.fontset': 'dejavusans'})
    fig, ax = plt.subplots(figsize=(8.0, 5.55))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.985)
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 5.55)
    ax.axis('off')
    navy = '#25394b'
    blue = '#eaf0f5'
    muted = '#526475'
    stop = '#894d3d'
    pale = '#f7eeea'
    white = '#ffffff'
    gray = '#edf0ef'
    line = '#557081'
    x1, x2 = (0.16, 4.78)
    w1, w2 = (4.05, 3.04)
    h = 0.65
    ys = [4.95, 4.04, 3.13, 2.22, 1.31, 0.4]
    main = [('Clinical counterfactual', 'Feasible diagnostic and treatment strategy'), ('Causal validity of marginals', 'Target population, time zero, endpoint, censoring'), ('Mathematical admissibility', '$\\mathcal{K}(\\varepsilon_G,\\varepsilon_L)\\ne\\varnothing$'), ('Partial identification', '$P(D>0\\mid T_R\\in I)$ and $Q(d\\mid I)$'), ('Sensitivity and uncertainty', '$[L(d),U(d)]$, $d_{\\rm rob}$, outer confidence region'), ('Medico-legal report', 'Supported conclusions and residual uncertainty')]
    for i, (title, desc) in enumerate(main):
        y = ys[i]
        bg = blue if i < 3 else gray if i < 5 else navy
        edge = navy if i == 5 else '#91a5b3'
        fg = 'white' if i == 5 else navy
        sub = 'white' if i == 5 else muted
        ax.add_patch(FancyBboxPatch((x1, y - h / 2), w1, h, boxstyle='round,pad=0.025,rounding_size=0.065', facecolor=bg, edgecolor=edge, linewidth=1.1, zorder=3))
        ax.text(x1 + 0.17, y + 0.105, f'{i + 1:02d}', ha='left', va='center', color=fg, fontsize=10, fontweight='bold', zorder=4)
        ax.text(x1 + 0.56, y + 0.105, title, ha='left', va='center', color=fg, fontsize=11.2, fontweight='semibold', zorder=4)
        ax.text(x1 + 0.56, y - 0.12, desc, ha='left', va='center', color=sub, fontsize=9.0, zorder=4)
        if i < 5:
            ax.add_patch(FancyArrowPatch((x1 + w1 / 2, y - h / 2 - 0.035), (x1 + w1 / 2, ys[i + 1] + h / 2 + 0.035), arrowstyle='-|>', mutation_scale=12, color=line, linewidth=1.1, zorder=2))
    exceptions = [('No feasible alternative', 'Do not quantify causal benefit'), ('Insufficient causal evidence', 'Obtain relevant clinical evidence\nor stop quantitative assessment'), ('Incompatible constraints', 'Document and reassess assumptions;\nstop if incompatibility persists')]
    for i, (title, desc) in enumerate(exceptions):
        y = ys[i]
        hh = 0.65 if i == 0 else 0.76
        ax.add_patch(FancyBboxPatch((x2, y - hh / 2), w2, hh, boxstyle='round,pad=0.025,rounding_size=0.065', facecolor=pale, edgecolor='#c4a398', linewidth=1.0, zorder=3))
        ax.text(x2 + 0.12, y + (0.105 if i == 0 else 0.17), title, ha='left', va='center', color=stop, fontsize=10.4, fontweight='semibold', zorder=4)
        ax.text(x2 + 0.12, y - (0.12 if i == 0 else 0.09), desc, ha='left', va='center', color='#654f48', fontsize=9.1, linespacing=1.25, zorder=4)
        ax.add_patch(FancyArrowPatch((x1 + w1 + 0.035, y), (x2 - 0.035, y), arrowstyle='-|>', mutation_scale=12, color=stop, linewidth=1.1, zorder=2))
    ax.text(x2 + 0.12, 1.64, 'Judicial assessment', fontsize=11.0, fontweight='semibold', color=navy, va='top')
    ax.text(x2 + 0.12, 1.36, 'Independent evaluation of all evidence,\nlegal classification and compensation', fontsize=9.5, color=muted, linespacing=1.4, va='top')
    ax.add_patch(FancyArrowPatch((x1 + w1 + 0.035, ys[-1]), (x2 + 0.05, ys[-1]), arrowstyle='-|>', mutation_scale=12, color=line, linewidth=1.1, linestyle='--', zorder=2))
    ax.plot([x2 + 0.05, x2 + 0.05], [ys[-1], 1.67], color=line, linewidth=0.9, linestyle='--', zorder=2)
    ax.patches[-1].remove()
    ax.lines[-1].remove()
    ax.add_patch(FancyArrowPatch((x1 + w1 + 0.035, ys[-1]), (x2 + 0.05, 0.98), connectionstyle='angle,angleA=0,angleB=90,rad=0', arrowstyle='-|>', mutation_scale=12, color=line, linewidth=1.1, linestyle='--', zorder=2))
    from pathlib import Path
    out = Path(__file__).resolve().parent / 'results'
    out.mkdir(exist_ok=True)
    fig.savefig(out / 'medicolegal_protocol.png', dpi=450, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    figures_1_to_3()
    figure_4()
    figures_5_and_6()
    figure_7()
