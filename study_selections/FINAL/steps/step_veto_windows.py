"""Janelas do veto do D0 de todos os canais vetados de uma vez (utils_selections/veto_config.py): veto_effective e
registro de selecao efetiva de cada canal, resumo e plots em RESULTS_D0_VETO/."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os

import numpy as np
import yaml

from utils_selections import channels as chreg
from utils_selections import datasets, effective_selection, veto_config, veto_uniform
from utils_selections.common import results_dir

COL = {"true": "#d62728", "mis": "#ff8c00", "strip": "#2ca02c"}
LABEL = {"true": r"true $D^0$", "mis": r"mis-ID $D^0$"}


def summary_dir(results_root):
    return os.path.join(results_root, "RESULTS_D0_VETO")


def var_label(ch, v):
    info = veto_uniform.parse(v, ch)
    sp, tex = chreg.get(ch).species, chreg.LATEX_SPECIES
    parts = [tex[info["hyp"][k - 1]] if info["hyp"][k - 1] == sp[k - 1] else rf"{tex[sp[k - 1]]}\to {tex[info['hyp'][k - 1]]}"
             for k in info["pair"]]
    return rf"$m_{{{''.join(map(str, info['pair']))}}}({parts[0]},\,{parts[1]})$"


def plot_widths(rows, means, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils_selections.plotting import FS, apply_lhcb_style, header

    apply_lhcb_style()
    xx = np.arange(len(rows))
    fig, axs = plt.subplots(1, 2, figsize=(46, 18))
    for ax, key, mkey, ylab in ((axs[0], "sigma_eff_mev", "sigma_mev", r"$\sigma_{\rm eff}$ [MeV/$c^2$]"),
                                (axs[1], "mu_mev", "mu_mev", r"$\mu$ [MeV/$c^2$]")):
        y = np.array([np.nan if r[key] is None else float(r[key]) for r in rows])
        for cls in veto_uniform.CLASSES:
            sel = np.array([r["class"] == cls for r in rows])
            used = sel & np.array([r["used"] for r in rows])
            ax.scatter(xx[used], y[used], s=340, color=COL[cls], edgecolor="black", zorder=5, label=f"{LABEL[cls]} fits")
            if (sel & ~used).any():
                ax.scatter(xx[sel & ~used], y[sel & ~used], s=340, marker="X", color=COL[cls], zorder=5,
                           label=f"{LABEL[cls]}: out of the mean")
            ax.axhline(means[cls][mkey], color=COL[cls], lw=3.5, ls="--",
                       label=f"mean, {LABEL[cls]}: {means[cls][mkey]:.2f} MeV")
        if key == "mu_mev":
            ax.axhline(chreg.D0_MASS_MEV, color="black", lw=2.5, ls=":", label=r"$m_{D^0}$ (PDG)")
            ax.set_ylim(np.nanmin(y) - 1.0, np.nanmax(y) + 3.0)
        else:
            ax.set_ylim(0, 1.7 * np.nanmax(y))
        ax.set_ylabel(ylab)
        ax.set_xticks(xx)
        ax.set_xticklabels([f"{r['channel']}  {var_label(r['channel'], r['variable'])}" for r in rows], rotation=65,
                           ha="right", fontsize=FS - 12)
        ax.legend(loc="upper left", fontsize=FS - 10, ncol=2)
        header(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_windows(effs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from utils_selections.plotting import FS, apply_lhcb_style, header

    apply_lhcb_style()
    edges = {s: float(np.sqrt(chreg.D0_MASS_MEV ** 2 + s * (chreg.MASS_MEV["K"] ** 2 - chreg.MASS_MEV["PI"] ** 2)))
             for s in (1, -1)}
    n = len(effs)
    fig, axs = plt.subplots(int(np.ceil(n / 2)), min(n, 2), figsize=(36, 13 * int(np.ceil(n / 2))), squeeze=False)
    for ax, (ch, eff) in zip(axs.flat, effs.items()):
        ticks, labels = [], []
        for yy, e in enumerate(eff["entries"]):
            parts = [((e["plain_lo_mev"], e["plain_hi_mev"]), COL[e["class"]])]
            for side, b in (e.get("bridge") or {}).items():
                parts.append(((e["plain_hi_mev"], b["end_mev"]) if side == "up" else (b["end_mev"], e["plain_lo_mev"]),
                              COL["strip"]))
            for (lo, hi), c in parts:
                ax.barh(yy, hi - lo, left=lo, height=0.7, color=c, edgecolor="black", lw=1.5)
            ticks.append(yy)
            labels.append(var_label(ch, e["variable"]))
        ax.axvline(chreg.D0_MASS_MEV, color="black", ls="--", lw=2.5)
        for s in (1, -1):
            ax.axvline(edges[s], color="black", ls=":", lw=3.5)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels, fontsize=FS - 6)
        ax.invert_yaxis()
        ax.set_xlim(1770, 1960)
        ax.set_xlabel(r"two-body mass [MeV/$c^2$]")
        header(ax, ch)
    for ax in axs.flat[n:]:
        ax.remove()
    handles = [Patch(facecolor=COL["true"], edgecolor="black", label=r"true $D^0$ window"),
               Patch(facecolor=COL["strip"], edgecolor="black", label="strip"),
               Patch(facecolor=COL["mis"], edgecolor="black", label=r"mis-ID $D^0$ window"),
               Line2D([], [], color="black", ls="--", lw=2.5, label=r"$m_{D^0}$ (PDG)"),
               Line2D([], [], color="black", ls=":", lw=3.5, label=f"mis-ID edges ({edges[-1]:.1f}, {edges[1]:.1f} MeV)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=FS - 6, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_table(effs, means, n_sigma, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils_selections.plotting import apply_lhcb_style, header

    apply_lhcb_style()
    head = ["channel", "variable", "class", r"window [MeV/$c^2$]", r"strip [MeV/$c^2$]",
            r"vetoed [MeV/$c^2$]"]
    rows, colors = [], []
    for ch, eff in effs.items():
        for e in eff["entries"]:
            strip = "-"
            for side, b in (e.get("bridge") or {}).items():
                strip = (f"{e['plain_hi_mev']:.1f} - {b['end_mev']:.1f}" if side == "up"
                         else f"{b['end_mev']:.1f} - {e['plain_lo_mev']:.1f}")
            rows.append([ch, var_label(ch, e["variable"]), LABEL[e["class"]],
                         f"{e['plain_lo_mev']:.1f} - {e['plain_hi_mev']:.1f}", strip,
                         f"{e['lo_mev']:.1f} - {e['hi_mev']:.1f}"])
            colors.append(COL[e["class"]])
    foot = [rf"{LABEL[c]}: $\mu$ = {m['mu_mev']:.2f} MeV, $\sigma_{{\rm eff}}$ = {m['sigma_mev']:.2f} MeV "
            f"(mean of {m['n_fits']} fits)" for c, m in means.items()]
    fig, ax = plt.subplots(figsize=(40, 2.2 + 1.25 * (len(rows) + 1)))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=head, loc="upper center", cellLoc="center",
                 colWidths=[0.1, 0.22, 0.13, 0.19, 0.17, 0.19])
    t.auto_set_font_size(False)
    t.set_fontsize(30)
    t.scale(1.0, 3.4)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("black")
        if i == 0:
            cell.set_text_props(weight="bold")
        elif j == 2:
            cell.get_text().set_color(colors[i - 1])
    fig.canvas.draw()
    y0 = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted()).y0
    ax.text(0.0, y0 - 0.03, "\n".join(foot), transform=ax.transAxes, ha="left", va="top", fontsize=30)
    header(ax)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run(channels, paths_config=None):
    rr = datasets.results_root(paths_config)
    s = veto_config.load_settings()
    chs = [chreg.assert_veto_allowed(c, "veto do D0").name for c in channels]
    fits = {}
    for ch in chs:
        fits[ch] = veto_uniform.load_fits(ch, rr)
        if fits[ch] is None:
            raise FileNotFoundError(f"{veto_uniform.fit_results_path(ch, rr)} nao existe -- rode os fits do D0 de {ch}")
    means, rows = veto_config.class_means(fits, s)
    effs = {}
    for ch in chs:
        eff = veto_config.effective(ch, veto_uniform.channel_variables(ch), means, s)
        out = os.path.join(results_dir(ch, rr, "VETO"), f"veto_effective_{ch}.yaml")
        with open(out, "w") as f:
            yaml.safe_dump(eff, f, sort_keys=False, width=1000)
        effective_selection.record(ch, "veto", eff["expression"], "steps/step_veto_windows.py",
                                   {"veto_effective": out, "settings": s["path"], "n_sigma": eff["n_sigma"],
                                    "strip": eff["strip"], "override": eff["override"]}, rr, paths_config)
        effs[ch] = eff
    d = summary_dir(rr)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "veto_windows_summary.yaml"), "w") as f:
        yaml.safe_dump({"channels": chs, "means": means, "fits": rows,
                        "windows": {ch: [{k: e[k] for k in ("variable", "class", "lo_mev", "hi_mev", "plain_lo_mev",
                                                             "plain_hi_mev", "source")} for e in eff["entries"]]
                                    for ch, eff in effs.items()}}, f, sort_keys=False, width=1000)
    plot_widths(rows, means, os.path.join(d, "D0_fit_widths.pdf"))
    plot_windows(effs, os.path.join(d, "D0_veto_windows.pdf"))
    plot_table(effs, means, float(s["n_sigma"]), os.path.join(d, "D0_veto_windows_table.pdf"))
    for ch, eff in effs.items():
        for e in eff["entries"]:
            print(f"[VETO] {ch:7s} {e['variable']:14s} {e['class']:4s} {e['lo_mev']:8.2f} < m < {e['hi_mev']:8.2f}  [{e['source']}]")


def main():
    p = argparse.ArgumentParser(description="Janelas do veto do D0 (todos os canais)")
    p.add_argument("--channels", nargs="+", required=True)
    p.add_argument("--paths-config", default=None)
    a = p.parse_args()
    run(a.channels, a.paths_config)


if __name__ == "__main__":
    main()
