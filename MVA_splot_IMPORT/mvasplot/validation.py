"""Figuras do sPlot (chamadas por splot.run): fits de massa, sWeights, cross-feeds e dado x MC, um PDF por figura."""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import massfit

C_DATA, C_MC, C_CORR, C_RATIO0 = "black", "#a6cee3", "#0b1d51", "#4a90c8"
C_SPECIES = {"sig": "#d62728", "comb": "#1f78b4"}
C_XF = ["#33a02c", "#ff7f00", "#6a3d9a", "#b15928"]
STYLE = {
    "font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 13,
    "axes.labelsize": 14, "axes.titlesize": 14, "axes.linewidth": 1.1,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 6, "ytick.major.size": 6, "xtick.minor.size": 3, "ytick.minor.size": 3,
    "legend.frameon": False, "figure.max_open_warning": 0, "axes.formatter.useoffset": False,
}


def _save(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def draw_mass(ax, axp, chi, lo, hi, total, comps, log, pts_label):
    chi2, ndf, edges, counts, exp = chi
    c, w = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    xg = np.linspace(lo, hi, 1200)
    hs = [ax.errorbar(c, counts, np.sqrt(counts), fmt="o", color=C_DATA, ms=3.5, lw=1, label=pts_label, zorder=5)]
    for lab, fn, col, ls in comps:
        hs += ax.plot(xg, w * fn(xg), color=col, lw=2, ls=ls, label=lab)
    hs += ax.plot(xg, w * total(xg), color="#08306b", lw=2.4, label="Total")
    if log:
        ax.set_yscale("log")
        ax.set_ylim(max(0.5, 0.3 * counts[counts > 0].min()), 8 * counts.max())
    else:
        ax.set_ylim(0, 1.25 * counts.max())
    ax.set_xlim(lo, hi)
    ax.set_ylabel(f"Candidates / ({w:.1f} MeV/$c^2$)")
    ax.tick_params(labelbottom=False)
    ax.text(0.97, 0.95, rf"$\chi^2$/ndf = {chi2 / ndf:.2f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=12, bbox=dict(fc="white", ec="0.7", boxstyle="round,pad=0.3"))
    pull = np.divide(counts - exp, np.sqrt(exp), out=np.zeros_like(exp), where=exp > 0)
    axp.bar(c, pull, width=w, color="0.6", edgecolor="0.45", lw=0.4)
    for v, ls in ((0, "-"), (-3, ":"), (3, ":")):
        axp.axhline(v, color="k" if v == 0 else "#d62728", lw=0.9, ls=ls)
    axp.set_ylim(-6, 6)
    axp.set_ylabel("Pull")
    return hs


def mass_pair(pdf, chi, lo, hi, xlabel, total, comps, pts_label, title):
    """Linear | log lado a lado, cada painel (com os pulls) quase quadrado."""
    fig = plt.figure(figsize=(16, 8.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1], hspace=0.05, wspace=0.27, left=0.07, right=0.98, top=0.9, bottom=0.09)
    for j, log in enumerate((False, True)):
        ax = fig.add_subplot(gs[0, j])
        axp = fig.add_subplot(gs[1, j], sharex=ax)
        hs = draw_mass(ax, axp, chi, lo, hi, total, comps, log, pts_label)
        ax.set_title("log scale" if log else "linear scale")
        axp.set_xlabel(xlabel)
        if not log:
            ax.legend(hs, [h.get_label() for h in hs], loc="upper left", fontsize=11)
    fig.suptitle(title, fontsize=17)
    _save(pdf, fig)


def data_components(r):
    model, shape, Nfit = r["model"], r["shape"], r["Nfit"]
    sh = lambda x: model.shapes(x, shape)
    comps, xf_cols = [], iter(C_XF)
    for i, s in enumerate(model.species):
        lab = {"sig": "Signal", "comb": "Combinatorial"}.get(s, f"Cross-feed {s[3:]}")
        comps.append((lab, (lambda ii: lambda x: Nfit[ii] * sh(x)[ii])(i), C_SPECIES.get(s) or next(xf_cols),
                      "-" if s == "sig" else "--"))
    return comps, (lambda x: Nfit @ sh(x))


def plot_signal_mc(pdf, r):
    from .splot import signal_pdf
    lo, hi, sig, n_mc = r["lo"], r["hi"], r["sig"], r["n_mc"]
    comps = [(k, (lambda kk: lambda x: n_mc * signal_pdf(x, sig, lo, hi, parts=True)[1][kk])(k), col, "--")
             for k, col in zip(("Gauss", "CB left tail", "CB right tail"), ("#33a02c", "#ff7f00", "#6a3d9a"))]
    mass_pair(pdf, r["chi_mc"], lo, hi, r["xlabel"], lambda x: n_mc * signal_pdf(x, sig, lo, hi), comps, "Signal MC",
              f"{r['decay']}: signal shape from MC" + ("" if r.get("sig_valid", True) else "   (Minuit status not valid)"))


def plot_data_fit(pdf, r):
    comps, total = data_components(r)
    s = r["shape"]
    mass_pair(pdf, r["chi_d"], r["lo"], r["hi"], r["xlabel"], total, comps, "Data",
              f"{r['decay']}: mass fit to data (both charges)   —   $N_{{sig}}$ = {r['N'][0]:,.0f} ± {r['N_err'][0]:,.0f},"
              f"   shift = {s['shift']:+.2f} MeV,   resolution scale = {s['scale']:.3f}")


def plot_sweights(pdf, r):
    comps, _ = data_components(r)
    g = np.linspace(r["lo"], r["hi"], 1500)
    Pg = r["model"].shapes(g, r["shape"])
    swg = r["V"] @ (Pg / (r["N"] @ Pg))
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    for i, (lab, _, col, _) in enumerate(comps):
        ax.plot(g, swg[i], color=col, lw=2.6, label=lab)
    ax.plot(g, swg.sum(0), color="k", ls=":", lw=1.8, label="Sum")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlim(r["lo"], r["hi"])
    ax.set_xlabel(r["xlabel"])
    ax.set_ylabel("sWeight")
    ax.set_title(f"{r['decay']}: sWeights")
    ax.legend(loc="lower center", fontsize=12, ncol=2)
    fig.tight_layout()
    _save(pdf, fig)


def plot_crossfeed(pdf, r, it, n_bins=60):
    """CB + CB no MC de UM cross-feed (linear | log, com pulls)."""
    from .splot import binned_chi2
    xlo, xhi = it["range"]
    res = it["result"]
    pars = [res["values"][k] for k in massfit.DOUBLE_CB_PARS]
    pdf_x = lambda x: massfit.double_cb_pdf(x, xlo, xhi, *pars)
    chi = binned_chi2(it["m"], pdf_x, len(pars), xlo, xhi, n_bins)
    fig_title = (f"{r['decay']}: cross-feed {it['src']} → {r['CH']}"
                 + ("" if it["valid"] else "  (not in the model)")
                 + f"   —   $\\mu$ = {res['values']['mu']:.1f} MeV,   $\\sigma_{{eff}}$ = {res['sigma_eff_mev']:.1f} MeV")
    mass_pair(pdf, chi, xlo, xhi, r["xlabel"], lambda x: it["m"].size * pdf_x(x), [], f"MC {it['src']} as {r['CH']}",
              fig_title)




PLOT_RC = {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
           "mathtext.fontset": "stix", "axes.linewidth": 1.4, "xtick.direction": "in", "ytick.direction": "in",
           "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True,
           "axes.formatter.useoffset": False}
C_VK = "#ff7f00"
LIM_PULL = 4.8


def edges_of(x_d, x_m, rng, n_bins):
    """Bins da variavel: plot_range ou 0.5-99.5% de dado + MC; variavel inteira com as bordas no meio dos inteiros."""
    allv = np.concatenate([x_d[np.isfinite(x_d)], x_m[np.isfinite(x_m)]])
    lo, hi = rng or np.percentile(allv, [0.5, 99.5])
    sample = allv[:: max(1, len(allv) // 20000)]
    if len(sample) and np.all(sample == np.round(sample)):
        step = max(1, int(np.ceil((hi - lo + 1) / n_bins)))
        return np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 0.5 + step, step)
    return np.linspace(float(lo), float(hi), int(n_bins) + 1)


def hnorm(x, w, e):
    ok = np.isfinite(x)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    a = np.histogram(x[ok], e, weights=w[ok])[0]
    v = np.histogram(x[ok], e, weights=w[ok] ** 2)[0]
    return a / a.sum(), np.sqrt(np.clip(v, 0, None)) / a.sum()


def pull(hd, hm):
    s = np.sqrt(hd[1] ** 2 + hm[1] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, (hd[0] - hm[0]) / s, np.nan)


def chi2_ndf(hd, hm):
    p = pull(hd, hm)
    ok = np.isfinite(p)
    return float((p[ok] ** 2).sum() / max(ok.sum() - 1, 1))


def validation_pages(out_dir, CH, decay, names, vd, vm, w_d, series, edges, labels, features, per_page=6, ncol=3):
    """Dado sWeighted (pontos), MC sem correcao (cheio) e o MC com cada peso de series (linhas), 6 variaveis por PDF
    (2 x 3); pull do MC sem correcao e da ultima serie (a final). series = [(pesos, rotulo, cor, linha, marcador,
    nome curto)]."""
    os.makedirs(out_dir, exist_ok=True)
    allser = [(None, "MC uncorrected", C_RATIO0, None, "s", "uncorrected")] + list(series)
    with_pull = [allser[0], allser[-1]]
    handles = ([Line2D([], [], color="k", marker="o", ls="none", ms=10, label=r"Data $\times$ sWeight"),
                Patch(fc=C_MC, ec="none", label="MC uncorrected")]
               + [Line2D([], [], color=c, lw=3.5, ls=ls, label=lab) for _, lab, c, ls, _, _ in series]
               + [Line2D([], [], color=c, marker=mk, ls="none", ms=11, label=f"pull: {nm}")
                  for _, _, c, _, mk, nm in with_pull])
    pages = [names[i:i + per_page] for i in range(0, len(names), per_page)]
    nrow = -(-per_page // ncol)
    W, H = 8.6 * ncol, 8.0 * nrow + 2.8
    paths = []
    with plt.rc_context(PLOT_RC):
        for gi, page in enumerate(pages, start=1):
            fig = plt.figure(figsize=(W, H))
            outer = fig.add_gridspec(nrow, ncol, hspace=0.36, wspace=0.3, top=1 - 2.8 / H, bottom=1.2 / H,
                                     left=1.8 / W, right=1 - 0.3 / W)
            for k, n in enumerate(page):
                e = edges[n]
                c = 0.5 * (e[1:] + e[:-1])
                hd = hnorm(vd[n], w_d, e)
                hs = [hnorm(vm[n], w, e) for w, *_ in allser]
                chis = [chi2_ndf(hd, h) for h in hs]
                inner = outer[k // ncol, k % ncol].subgridspec(2, 1, height_ratios=[3, 1.25], hspace=0.06)
                ax = fig.add_subplot(inner[0])
                axp = fig.add_subplot(inner[1], sharex=ax)
                ax.stairs(hs[0][0], e, fill=True, color=C_MC, lw=0)
                for h, (_, _, col, ls, _, _) in zip(hs[1:], series):
                    ax.stairs(h[0], e, color=col, lw=3, ls=ls)
                ax.errorbar(c, hd[0], hd[1], fmt="o", color="k", ms=5, lw=1.4, zorder=5)
                ax.set_ylim(0, 1.75 * max([hd[0].max()] + [h[0].max() for h in hs]))
                ax.set_xlim(e[0], e[-1])
                ax.tick_params(labelbottom=False, labelsize=18)
                ax.text(0.03, 0.95, rf"$\chi^2$/ndf: {chis[0]:.1f} $\rightarrow$ {chis[-1]:.1f}", transform=ax.transAxes,
                        va="top", fontsize=20)
                if n in features:
                    ax.text(0.97, 0.95, "MVA input", transform=ax.transAxes, va="top", ha="right", fontsize=18,
                            color="0.35")
                for i_s, (h, (_, _, col, _, mk, _)) in enumerate(((hs[0], allser[0]), (hs[-1], allser[-1]))):
                    p = pull(hd, h)
                    xs = c + (i_s - 0.5) * 0.16 * np.diff(e)
                    ins = np.abs(p) <= LIM_PULL
                    axp.plot(xs[ins], p[ins], mk, color=col, ms=5.5)
                    for sgn, mk_out in ((1, "^"), (-1, "v")):
                        o = sgn * p > LIM_PULL
                        axp.plot(xs[o], np.full(int(o.sum()), sgn * LIM_PULL), mk_out, color=col, ms=8)
                axp.axhline(0, color="k", lw=1.2)
                axp.axhspan(-2, 2, color="0.9", zorder=0)
                axp.set_ylim(-5.6, 5.6)
                axp.set_yticks([-4, -2, 0, 2, 4])
                axp.tick_params(labelsize=18)
                axp.set_xlabel(labels[n], fontsize=23)
                if k % ncol == 0:
                    ax.set_ylabel("Fraction / bin", fontsize=23)
                    axp.set_ylabel("Pull", fontsize=23)
            fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=20,
                       bbox_to_anchor=(0.5, 1 - 0.75 / H), frameon=False)
            fig.suptitle(f"{decay}: signal in data (sWeighted) vs truth-matched MC   ({gi}/{len(pages)})", fontsize=28,
                         y=1 - 0.12 / H)
            paths.append(os.path.join(out_dir, f"splot_validation_{CH}_{gi}.pdf"))
            fig.savefig(paths[-1], bbox_inches="tight")
            plt.close(fig)
    return paths


def sweights_blocks(path, rs):
    """sWeight de cada especie x massa e a soma, um painel por bloco (rs = {bloco: r})."""
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, len(rs), figsize=(12 * len(rs), 10.5), sharey=True, squeeze=False)
        for ax, (b, r) in zip(axes[0], rs.items()):
            comps, _ = data_components(r)
            g = np.linspace(r["lo"], r["hi"], 1500)
            Pg = r["model"].shapes(g, r["shape"])
            swg = r["V"] @ (Pg / (r["N"] @ Pg))
            for i, (lab, _, col, _) in enumerate(comps):
                ax.plot(g, swg[i], color=col, lw=3.5, label=lab)
            ax.plot(g, swg.sum(0), color="k", ls=":", lw=2.5, label="Sum")
            ax.axhline(0, color="0.5", lw=1)
            ax.set_xlim(r["lo"], r["hi"])
            ax.set_xlabel(r["xlabel"], fontsize=26)
            ax.tick_params(labelsize=20)
            ax.set_title(r.get("block_label", b), fontsize=24)
        lo_y, hi_y = axes[0, 0].get_ylim()
        axes[0, 0].set_ylim(lo_y, hi_y + 0.45 * (hi_y - lo_y))
        axes[0, 0].set_ylabel("sWeight", fontsize=28)
        for ax in axes[0]:
            ax.legend(fontsize=20, loc="upper center", ncol=2)
        fig.suptitle(f"{next(iter(rs.values()))['decay']}: sWeights of each species", fontsize=30)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return path


def nlt_ratio(path, nlt, decay):
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(16, 9))
        for i, (b, (edges, ratio)) in enumerate(nlt.items()):
            ax.stairs(ratio, edges, lw=3, color=plt.cm.tab10(i), label=b)
        ax.axhline(1, color="0.5", ls="--", lw=2)
        lo_r, hi_r = min(r.min() for _, r in nlt.values()), max(r.max() for _, r in nlt.values())
        pad = 0.1 * (hi_r - lo_r) if hi_r > lo_r else 0.1
        ax.set_ylim(lo_r - pad, hi_r + 5 * pad)
        ax.set_xlabel("nLongTracks", fontsize=28)
        ax.set_ylabel(r"$w_{nLT}$ = data / MC", fontsize=28)
        ax.tick_params(labelsize=22)
        ax.legend(fontsize=22, loc="upper center", ncol=len(nlt))
        ax.set_title(f"{decay}: nLongTracks weight per block", fontsize=26)
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return path


def closure_roc(path, rocs, decay):
    names = {"uncorrected": ("MC uncorrected", C_RATIO0), "final": (r"MC $\times\, w_{FINAL}$", C_CORR)}
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(14, 14))
        for k, (auc, fpr, tpr) in rocs.items():
            ax.plot(fpr, tpr, lw=4.5, color=names[k][1], label=f"{names[k][0]}: AUC = {auc:.3f}")
        ax.plot([0, 1], [0, 1], color="k", ls="--", lw=2.5, label="AUC = 0.5 (MC = data)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_box_aspect(1)
        ax.set_xlabel("MC classified as data (false positive rate)", fontsize=28)
        ax.set_ylabel("data classified as data (true positive rate)", fontsize=28)
        ax.tick_params(labelsize=24)
        ax.legend(fontsize=26, loc="lower right")
        ax.set_title(f"{decay}: data (sWeighted) vs MC classifier", fontsize=30)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return path


def _sdp_maps(xm, xd, w_d, w_mc, em, et, min_count=10):
    def h2(X, w):
        return np.histogram2d(X[:, 0], X[:, 1], [em, et], weights=w)[0]
    hd, vd = h2(xd, w_d), h2(xd, w_d ** 2)
    hm, vm = h2(xm, w_mc), h2(xm, w_mc ** 2)
    k = hd.sum() / hm.sum()
    hm, vm = hm * k, vm * k ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio, pl = hd / hm, (hd - hm) / np.sqrt(vd + vm)
    mask = (h2(xm, None) < min_count) | ~np.isfinite(pl)
    ratio, pl = np.ma.masked_where(mask, ratio), np.ma.masked_where(mask, pl)
    return ratio, pl, float((pl ** 2).sum() / max(pl.count(), 1))


def sdp_reweighter(path, xm, xd, w_d, w_before, w_after, decay, fold, n_bins=50):
    """Dado / MC no SDP antes (w_nLT) e depois (w_FINAL) da correcao, e o pull depois."""
    from .dalitz import _style
    em, et = np.linspace(0, 1, n_bins + 1), np.linspace(0, 0.5 if fold else 1.0, (n_bins // 2 if fold else n_bins) + 1)
    r_b, _, c_b = _sdp_maps(xm, xd, w_d, w_before, em, et)
    r_a, p_a, c_a = _sdp_maps(xm, xd, w_d, w_after, em, et)
    with _style():
        fig, axes = plt.subplots(1, 3, figsize=(48, 15))
        for ax, (mm, title, kw, cbl) in zip(axes, (
                (r_b, r"Data / MC, $w_{nLT}$ (SDP)", dict(cmap="RdBu_r", vmin=0, vmax=2), "Data / MC"),
                (r_a, r"Data / MC, $w_{FINAL}$ (SDP)", dict(cmap="RdBu_r", vmin=0, vmax=2), "Data / MC"),
                (p_a, r"Pull, $w_{FINAL}$ (SDP)", dict(cmap="PuOr", vmin=-4, vmax=4), r"(Data $-$ MC) / $\sigma$"))):
            mesh = ax.pcolormesh(em, et, mm.T, **kw)
            cb = plt.colorbar(mesh, ax=ax)
            cb.ax.tick_params(labelsize=40)
            cb.set_label(cbl, fontsize=40)
            ax.set_title(title, fontsize=40)
            ax.set_xlabel(r"$m'$", fontsize=40)
            ax.set_ylabel(r"$\theta'_{\rm folded}$" if fold else r"$\theta'$", fontsize=40)
            ax.set_box_aspect(1)
            ax.tick_params(axis="both", which="major", labelsize=36)
        fig.suptitle(f"{decay}" + rf":   $\chi^2$/ndf {c_b:.1f} $\rightarrow$ {c_a:.1f}", fontsize=44)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(path)
        plt.close(fig)
    return path, {"before": c_b, "after": c_a}


def _one(path, draw, *args):
    with PdfPages(path) as pdf:
        draw(pdf, *args)
    return path


def make_block(r, results_dir, tag):
    """Fits de massa e sWeights de UM bloco em <results_dir>/fits (sufixo _<bloco>)."""
    CH = r["CH"]
    fits = os.path.join(results_dir, "fits")
    os.makedirs(fits, exist_ok=True)
    sfx = f"_{tag}" if tag else ""
    with plt.rc_context(STYLE):
        return {
            "fit_signal_mc": _one(os.path.join(fits, f"splot_fit_signal_mc_{CH}{sfx}.pdf"), plot_signal_mc, r),
            "fit_data": _one(os.path.join(fits, f"splot_fit_data_{CH}{sfx}.pdf"), plot_data_fit, r),
            "sweights": _one(os.path.join(fits, f"splot_sweights_{CH}{sfx}.pdf"), plot_sweights, r),
        }


def make_crossfeeds(r, results_dir):
    CH = r["CH"]
    fits = os.path.join(results_dir, "fits")
    os.makedirs(fits, exist_ok=True)
    with plt.rc_context(STYLE):
        return [_one(os.path.join(fits, f"splot_fit_crossfeed_{it['src']}_{CH}.pdf"), plot_crossfeed, r, it)
                for it in r["xf"] if it["result"] is not None]
