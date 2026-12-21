"""Plots do estudo de PID tight, os mesmos do notebook 09 (um PDF por figura em RESULTS_<CH>/PID_TIGHT/, com o numero
da secao do notebook no nome)."""

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from matplotlib import patheffects
from matplotlib.backends.backend_pdf import PdfPages

from . import channels as chreg
from . import pid_vars
from .pid_tight import centers, chi2_ndf, edges_of
from .plotting import (COLORS, FS, PEAK_COLORS, SIGNAL_PART_COLORS, apply_lhcb_style, count_axis, finish, header,
                       legend, note, chi2_text, wall)

Q = ("^{\\pm}", "^{\\pm}", "^{\\mp}")
RULE_LABEL = {"max": "maximum", "plateau": "end of plateau", "fixed": "chosen"}
MAP_LEG = dict(frameon=True, facecolor="white", framealpha=0.85, edgecolor="black")
MASS_LEG = dict(frameon=True, facecolor="white", framealpha=0.9, edgecolor="black", handlelength=2.6)
PANEL = (20, 15)


def loose_label(setup):
    return "PID loose + extra cuts" if setup.extra else "PID loose"


def tex(ch):
    return " ".join(chreg.LATEX_SPECIES[s] for s in chreg.get(ch).species)


def misid_label(src, dst):
    return f"${tex(src)} \\to {tex(dst)}$"


def mass_label(ch):
    return "$m(" + ",".join(chreg.LATEX_SPECIES[s] for s in chreg.get(ch).species) + ")$ [MeV/$c^2$]"


def bin_label(e):
    return f"Candidates / ({np.round(e[1] - e[0], 2):g} MeV/$c^2$)"


def role_tex(ch, j):
    return "$" + chreg.LATEX_SPECIES[chreg.get(ch).species[j]] + Q[j] + "$"


def t_name(R, sp):
    return (r"$t_K$" if sp == "K" else r"$t_\pi$") if R.setup.mixed else r"$t$"


def axis_label(R, sp, with_cut=True):
    sps = chreg.get(R.setup.ch).species
    idx = [i for i, s in enumerate(sps) if s == sp]
    tracks = "$" + "".join(chreg.LATEX_SPECIES[sp] + Q[i] for i in idx) + "$"
    who = ("kaon" if sp == "K" else "pion") + ("s" if len(idx) > 1 else "")
    out = f"{tracks} ({who}): {pid_vars.TEX[sp]}"
    return out + rf" $>$ {t_name(R, sp)}" if with_cut else out


def cut_text(R, ij=None):
    k, l = R.opt if ij is None else ij
    s, T = R.setup, R.setup.T
    parts = []
    if s.has_k:
        parts.append(f"{t_name(R, 'K')} = {T[k]:.3f}")
    if s.has_pi:
        parts.append(f"{t_name(R, 'PI')} = {T[l]:.3f}")
    return ", ".join(parts)


def _hist_points(ax, n, e, label, ms=6):
    hep.histplot(n, e, ax=ax, histtype="errorbar", yerr=np.sqrt(n), color=COLORS["data"], marker="o", markersize=ms,
                 label=label, zorder=5)


def plot_mc_fit(R, pdf):
    f, e, ch = R.mcfit, R.mcfit["edges"], R.setup.ch
    fig, ax = plt.subplots(figsize=PANEL)
    _hist_points(ax, f["n"], e, "MC", ms=5)
    ax.plot(f["x"], f["curve"], color=COLORS["signal"], lw=4, label="2 Crystal Ball + Gaussian")
    for comp, c, ls, lab in zip(f["comps"], SIGNAL_PART_COLORS, ("--", "-.", ":"),
                                ("Crystal Ball (left tail)", "Crystal Ball (right tail)", "Gaussian")):
        ax.plot(f["x"], comp, color=c, lw=3.5, ls=ls, label=lab)
    ax.set_xlim(e[0], e[-1])
    ax.set_ylim(0, 1.05 * f["n"].max())
    ax.set_xlabel(mass_label(ch))
    count_axis(ax, f["n"].max(), bin_label(e))
    note(ax, chi2_text(f["chi2"]))
    legend(ax, title=rf"$\mu$ = {f['v']['mu']:.1f}, $\sigma_\mathrm{{eff}}$ = {f['sigma_eff']:.1f} MeV")
    header(ax, ch, data=False)
    finish(fig, pdf)


def plot_templates(R, pdf):
    ch, peaks = R.setup.ch, R.setup.peaks
    fig, axs = plt.subplots(1, len(peaks), figsize=(PANEL[0] * len(peaks), PANEL[1]), squeeze=False)
    for ax, src in zip(axs[0], peaks):
        f, e = R.tfit[src], R.tfit[src]["edges"]
        _hist_points(ax, f["n"], e, "MC")
        if f["used"]:
            ax.plot(f["x"], f["curve"], color=PEAK_COLORS[0], lw=4, label="2 Crystal Ball")
        ax.set_xlim(e[0], e[-1])
        ax.set_ylim(0, 1.05 * max(f["n"].max(), 1.0))
        ax.set_xlabel(mass_label(ch))
        count_axis(ax, max(f["n"].max(), 1.0), bin_label(e))
        if f["used"]:
            note(ax, chi2_text(f["chi2"]))
        legend(ax, title=misid_label(src, ch) + ("" if f["used"] else " (too few events)"))
        header(ax, ch, data=False)
    finish(fig, pdf)


def draw_fit(ax, R, F, title):
    ch, e, x = R.setup.ch, F["plot_edges"], F["plot_x"]
    _hist_points(ax, F["plot_n"], e, "data")
    ax.plot(x, sum(F["plot_parts"].values()), color=COLORS["total"], lw=4, label="fit", zorder=4)
    ax.plot(x, F["plot_parts"]["signal"], color=COLORS["signal"], lw=3, ls="--", label="signal")
    for i, s in enumerate(F["peaks"]):
        ax.plot(x, F["plot_parts"][s], color=PEAK_COLORS[i % len(PEAK_COLORS)], lw=3, ls="-.", label=misid_label(s, ch))
    ax.plot(x, F["plot_parts"]["comb"], color=COLORS["comb"], lw=3, ls=":", label="combinatorial")
    ax.axvspan(*F["win"], color=COLORS["window"], alpha=0.2, lw=0, gid="free")
    ax.set_xlim(e[0], e[-1])
    ax.set_ylim(0, 1.05 * F["plot_n"].max())
    ax.set_xlabel(mass_label(ch))
    count_axis(ax, F["plot_n"].max(), bin_label(e))
    note(ax, chi2_text(F["chi2"]))
    legend(ax, title=title)
    header(ax, ch)


def plot_data_fit(R, F, title, pdf):
    fig, ax = plt.subplots(figsize=PANEL)
    draw_fit(ax, R, F, title)
    finish(fig, pdf)


def plot_tight_variables(R, pdf, with_cut):
    s, ch = R.setup, R.setup.ch
    keys = [(k, sp) for k, sp, has in (("k", "K", s.has_k), ("p", "PI", s.has_pi)) if has]
    w = R.dfit["win"]
    sig_sel = (R.sig["m"] > w[0]) & (R.sig["m"] < w[1])
    sb_sel = (R.data["m"] >= s.sideband[0]) & (R.data["m"] < s.sideband[1])
    ve = np.linspace(0.0, 1.0, 101)
    fig, axs = plt.subplots(1, len(keys), figsize=(21 * len(keys), 16), squeeze=False)
    for ax, (key, sp) in zip(axs[0], keys):
        hs = np.histogram(R.sig[key][sig_sel], ve, density=True)[0]
        hb = np.histogram(R.data[key][sb_sel], ve, density=True)[0]
        hep.histplot(hs, ve, ax=ax, histtype="step", color=COLORS["signal"], lw=4, label="signal (MC)")
        hep.histplot(hb, ve, ax=ax, histtype="step", color=COLORS["sideband"], lw=4, label="sideband (data)")
        if with_cut:
            tcut = s.T[R.opt[0] if key == "k" else R.opt[1]]
            wall(ax, tcut, color=COLORS["sideband"], ls="--", lw=4, label=f"PID tight: {t_name(R, sp)} = {tcut:.3f}")
        ax.set_xlim(0, 1)
        ax.set_yscale("log")
        ax.set_ylim(0.5 * min(hs[hs > 0].min(), hb[hb > 0].min()), 2 * max(hs.max(), hb.max()))
        ax.set_xlabel(axis_label(R, sp, with_cut=False))
        ax.set_ylabel("normalized")
        legend(ax, log=True, title="PID loose")
        header(ax, ch)
    finish(fig, pdf)


def sideband_panel(ax, R, ij, title):
    s, r, d, (k, l) = R.setup, R.scan, R.data, ij
    cut = (d["k"] > s.T[k]) & (d["p"] > s.T[l])
    lo, hi = s.fit_range[0], s.sideband[1]
    e = edges_of(lo, hi, s.bins["plot"])
    h = np.histogram(d["m"][cut], e)[0].astype(float)
    sbe = edges_of(*s.sideband, s.bins["sideband"])

    def curve(x):
        return np.exp(r["a"][k, l] + r["b"][k, l] * (x - sbe[0]) / 100.0) * s.bins["plot"] / s.bins["sideband"]

    _hist_points(ax, h, e, "data")
    xs, xe = np.linspace(s.sideband[0], s.sideband[1], 300), np.linspace(lo, s.sideband[0], 300)
    ax.plot(xs, curve(xs), color=COLORS["sideband"], lw=4, label="exponential (sideband fit)")
    ax.plot(xe, curve(xe), color=COLORS["sideband"], lw=4, ls="--", label="extrapolation")
    ax.axvspan(*R.dfit["win"], color=COLORS["window"], alpha=0.2, lw=0, gid="free")
    wall(ax, s.sideband[0], color="black", ls=":", lw=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1.05 * h.max())
    ax.set_xlabel(mass_label(s.ch))
    count_axis(ax, h.max(), bin_label(e))
    hs = np.histogram(d["m"][cut], sbe)[0].astype(float)
    note(ax, chi2_text(chi2_ndf(hs, np.exp(r["a"][k, l] + r["b"][k, l] * (centers(sbe) - sbe[0]) / 100.0), 2)))
    legend(ax, title=f"{title}\n$B$ = {r['B'][k, l]:,.0f}")
    header(ax, s.ch)


def plot_sideband(R, ij, title, pdf):
    fig, ax = plt.subplots(figsize=PANEL)
    sideband_panel(ax, R, ij, title)
    finish(fig, pdf)


def plot_sideband_evolution(R, pdf, n=6):
    """Fit da sideband do sem corte (PID loose) ate o corte escolhido, em 2 x 3: cortes no caminho reto entre os
    dois pontos da grade de (t_K, t_pi)."""
    k1, l1 = R.opt
    steps = list(dict.fromkeys((int(round(k1 * f)), int(round(l1 * f))) for f in np.linspace(0.0, 1.0, n)))
    fig, axs = plt.subplots(2, 3, figsize=(3 * PANEL[0], 2 * PANEL[1]), squeeze=False)
    for ax, ij in zip(axs.flat, steps):
        title = loose_label(R.setup) if ij == (0, 0) else (("PID tight: " if ij == R.opt else "") + cut_text(R, ij))
        sideband_panel(ax, R, ij, title)
    for ax in list(axs.flat)[len(steps):]:
        ax.set_axis_off()
    finish(fig, pdf)


def map_panel(fig, ax, R, z, label, view=(1.0, 1.0), contour=None, lines=None, lines_label=None, data=True):
    T, ch = R.setup.T, R.setup.ch
    nx, ny = (int(np.searchsorted(T, v + 1e-9)) for v in view)
    tx, ty, zz = T[:nx], T[:ny], z[:nx, :ny]
    pc = ax.pcolormesh(tx, ty, zz.T, shading="nearest", cmap="viridis")
    cbar = fig.colorbar(pc, ax=ax)
    cbar.set_label(label)
    cbar.ax.tick_params(labelsize=FS - 4)
    if contour is not None and np.nanmin(zz) < contour < np.nanmax(zz):
        halo = [patheffects.Stroke(linewidth=7, foreground="black"), patheffects.Normal()]
        ax.contour(tx, ty, zz.T, levels=[contour], colors="white", linewidths=4).set_path_effects(halo)
        ax.plot([], [], color="white", lw=4, path_effects=halo,
                label=rf"plateau: FOM $\geq$ {R.setup.plateau():g} $\times$ maximum")
    k, l = R.opt
    if lines is not None:
        ll = lines[:nx, :ny]
        lev = np.array([float(f"{x:.2g}") for x in np.nanquantile(ll, np.linspace(0.1, 0.9, int(R.setup.cfg["n_lines"])))])
        lev[np.argmin(np.abs(lev - lines[k, l]))] = float(f"{lines[k, l]:.3g}")
        lev = np.unique(lev[(lev > np.nanmin(ll)) & (lev < np.nanmax(ll))])
        cs = ax.contour(tx, ty, ll.T, levels=lev, colors="black", linewidths=3)
        ax.clabel(cs, inline=True, fontsize=FS - 12, fmt="%.3g")
        ax.plot([], [], color="black", lw=3, label=lines_label)
    ax.plot(T[k], T[l], marker="*", ms=50, color="white", mec="black", mew=3, ls="none",
            label=f"{RULE_LABEL[R.rule]}: {cut_text(R)}")
    ax.set_xlim(0, view[0])
    ax.set_ylim(0, view[1])
    ax.set_xlabel(axis_label(R, "K"))
    ax.set_ylabel(axis_label(R, "PI"))
    ax.legend(loc="upper left", **MAP_LEG)
    header(ax, ch, data=data)


def _view(R):
    return tuple((R.setup.cfg.get("zoom") or {}).get(R.setup.ch, (1.0, 1.0)))


def plot_fom_map(R, pdf):
    r = R.scan
    fig, ax = plt.subplots(figsize=(26, 20))
    map_panel(fig, ax, R, np.where(r["valid"], r["fom"], np.nan), r"$S/\sqrt{S+B}$", view=_view(R),
              contour=R.setup.plateau() * r["fom"][R.best])
    finish(fig, pdf)


def plot_efficiency_map(R, pdf):
    r = R.scan
    fig, ax = plt.subplots(figsize=(26, 20))
    map_panel(fig, ax, R, r["eff_s"], r"$\varepsilon_S$ (MC)", view=_view(R), lines=r["B_comb"] / r["B_comb"][0, 0],
              lines_label=r"$\varepsilon_B$ (sideband fit)")
    finish(fig, pdf)


def plot_misid_maps(R, pdf):
    r, peaks = R.scan, R.dfit["peaks"]
    fig, axs = plt.subplots(1, len(peaks), figsize=(26 * len(peaks), 20), squeeze=False)
    for ax, src in zip(axs[0], peaks):
        map_panel(fig, ax, R, r["eff_pk"][src], r"$\varepsilon$ " + misid_label(src, R.setup.ch) + " (MC)",
                  view=_view(R), data=False)
    finish(fig, pdf)


def plot_curves(R, pdf):
    r, s, T = R.scan, R.setup, R.setup.T
    sp = "K" if s.has_k else "PI"
    take = (lambda a: a[:, 0]) if sp == "K" else (lambda a: a[0, :])
    opt = R.opt[0] if sp == "K" else R.opt[1]
    mx = R.best[0] if sp == "K" else R.best[1]
    valid = take(r["valid"])
    panels = [([(r["fom"], "black", r"$S/\sqrt{S+B}$")], "figure of merit"),
              ([(r["eff_s"], COLORS["signal"], r"$\varepsilon_S$ (MC)"),
                (r["B_comb"] / r["B_comb"][0, 0], COLORS["sideband"], r"$\varepsilon_B$ (sideband fit)")]
               + [(r["eff_pk"][src], PEAK_COLORS[i % len(PEAK_COLORS)], r"$\varepsilon$ " + misid_label(src, s.ch)
                   + " (MC)") for i, src in enumerate(R.dfit["peaks"])], "efficiency")]
    fig, axs = plt.subplots(1, 2, figsize=(42, 16))
    for i, (ax, (cv, ylab)) in enumerate(zip(axs, panels)):
        top = 0.0
        for arr, c, lab in cv:
            y = np.where(valid, take(arr), np.nan)
            ax.plot(T, y, color=c, lw=4, label=lab)
            top = max(top, np.nanmax(y) if np.isfinite(y).any() else 0.0)
        if i == 0:
            ax.axhline(s.plateau() * take(r["fom"])[mx], color="black", ls=":", lw=3)
        wall(ax, T[opt], color="black", ls="--", lw=3.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05 * top if top > 0 else 1.0)
        ax.set_xlabel(axis_label(R, sp))
        ax.set_ylabel(ylab)
        legend(ax, title=f"{RULE_LABEL[R.rule]}: $t$ = {T[opt]:.3f}")
        header(ax, s.ch)
    finish(fig, pdf)


def plot_mass(R, pdf):
    s, d = R.setup, R.data
    e = edges_of(*s.cfg["mass_plot_mev"], s.bins["plot"])
    cut = R.tight_mask
    h0, h1 = np.histogram(d["m"], e)[0].astype(float), np.histogram(d["m"][cut], e)[0].astype(float)
    fig, ax = plt.subplots(figsize=PANEL)
    hep.histplot(h0, e, ax=ax, histtype="step", color=COLORS["loose"], lw=3.5, label="PID loose")
    hep.histplot(h1, e, ax=ax, histtype="step", color=COLORS["tight"], lw=3.5, label=f"PID tight: {cut_text(R)}")
    ax.set_xlim(e[0], e[-1])
    ax.set_ylim(0, 1.05 * h0.max())
    count_axis(ax, h0.max(), bin_label(e))
    ax.set_xlabel(mass_label(s.ch))
    legend(ax, **MASS_LEG)
    header(ax, s.ch)
    finish(fig, pdf)


def plot_probnn(R, pdf):
    q, cut = R.data["q"], R.tight_mask
    qe = np.linspace(0.0, 1.0, 101)
    fig, axs = plt.subplots(2, 3, figsize=(63, 34))
    for row, var in enumerate((r"ProbNN$_K$", r"ProbNN$_\pi$")):
        for j in range(3):
            ax, col = axs[row, j], 3 * row + j
            h0 = np.histogram(q[:, col], qe)[0].astype(float)
            h1 = np.histogram(q[cut, col], qe)[0].astype(float)
            hep.histplot(h0, qe, ax=ax, histtype="step", color=COLORS["loose"], lw=3.5, label="PID loose")
            hep.histplot(h1, qe, ax=ax, histtype="step", color=COLORS["tight"], lw=3.5, label=f"PID tight: {cut_text(R)}")
            ax.set_xlim(0, 1)
            ax.set_yscale("log")
            ax.set_ylim(0.5, 2 * h0.max())
            ax.set_xlabel(f"{var} of " + role_tex(R.setup.ch, j))
            ax.set_ylabel("candidates / 0.01")
            legend(ax, log=True)
            header(ax, R.setup.ch)
    finish(fig, pdf)


def write_all(R, out_dir):
    apply_lhcb_style()
    plt.rcParams.update({"legend.fontsize": FS - 3, "legend.title_fontsize": FS - 3})
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "*.pdf")):
        os.remove(old)
    s, ch = R.setup, R.setup.ch
    jobs = [("02_signal_mc_fit", plot_mc_fit)]
    if s.peaks:
        jobs.append(("03_misid_mc_fits", plot_templates))
    jobs += [("04_fit_pid_loose", lambda R_, p: plot_data_fit(R_, R_.dfit, loose_label(s), p)),
             ("05_tight_variables", lambda R_, p: plot_tight_variables(R_, p, False)),
             ("07_sideband_fit_pid_loose", lambda R_, p: plot_sideband(R_, (0, 0), loose_label(s), p)),
             ("07_sideband_fit_pid_tight", plot_sideband_evolution)]
    if s.mixed:
        jobs += [("08_fom_map", plot_fom_map), ("08_efficiency_map", plot_efficiency_map)]
        if R.dfit["peaks"]:
            jobs.append(("08_misid_efficiency_maps", plot_misid_maps))
    else:
        jobs.append(("09_fom_efficiency_curves", plot_curves))
    jobs += [("10_fit_pid_tight", lambda R_, p: plot_data_fit(R_, R_.tfit_tight, f"PID tight: {cut_text(R_)}", p)),
             ("11_mass_loose_tight", plot_mass), ("12_probnn_loose_tight", plot_probnn),
             ("14_tight_variables_cut", lambda R_, p: plot_tight_variables(R_, p, True))]
    out = []
    for name, fn in jobs:
        path = os.path.join(out_dir, f"{name}_{ch}.pdf")
        with PdfPages(path) as pdf:
            fn(R, pdf)
        out.append(path)
    return out
