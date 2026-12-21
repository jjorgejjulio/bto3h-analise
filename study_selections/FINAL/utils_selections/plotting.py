"""Estilo de plotagem compartilhado (LHCb, via mplhep) usado por todos os modulos que geram PDFs
(efficiency_analyzer, fits_veto, step6_final_summary), para que todo o pipeline tenha uma aparencia
consistente."""

import functools

import matplotlib.pyplot as plt
import numpy as np

try:
    import mplhep as hep
except Exception:
    hep = None

_STYLE_APPLIED = False

FIT_FONTSIZE = {
    "title": 36, "label": 32, "tick": 30, "legend": 26, "text": 26,
}

FIT_COLOR = {
    "data": "black",
    "total": "black",
    "signal": "#1f4fd8",
    "peaking": "#e6ac00",
    "comb": "#d62728",
    "window": "#9ec5ff",
}

FIT_PEAKING_COLORS = ["#e6ac00", "#a67c00", "#ffd24d", "#c98a00", "#ffe680", "#806000"]

SPLOT_VALIDATION_FONTSIZE = {"title": 22, "label": 20, "tick": 16, "legend": 14, "text": 15}
SPLOT_VALIDATION_COLOR = {
    "data_sig": "black",
    "mc": "#9ecae1",
    "mc_edge": "#3182bd",
    "mc_nlt": "#d62728",
    "data_comb": "#7d3c98",
    "sideband": "#f4a6a6",
    "sideband_edge": "#d62728",
}


def apply_fit_axes_style(ax, title=None, xlabel="Mass [GeV/c²]", ylabel=None, legend_loc="upper right",
                          fontsize=None):
    """Aplica title/labels/legend/ticks no tamanho padrao (FIT_FONTSIZE) a um Axes de plot de fit -- chame no final,
    depois de desenhar tudo."""
    fs = fontsize or FIT_FONTSIZE
    if title is not None:
        ax.set_title(title, fontsize=fs["title"], fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=fs["label"])
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=fs["label"])
    ax.tick_params(axis="both", which="major", labelsize=fs["tick"])
    if legend_loc:
        ax.legend(fontsize=fs["legend"], loc=legend_loc, frameon=True)


def apply_padded_xlim(ax, x_range, frac=0.03):
    """Da uma margem extra (fracao do intervalo, 3% por padrao) alem do x_range configurado para um histograma."""
    if not x_range:
        return
    lo, hi = x_range
    if hi <= lo:
        return
    pad = (hi - lo) * frac
    ax.set_xlim(lo - pad, hi + pad)


def fit_text_box(ax, text, x=0.04, y=0.95, va="top", ha="left", fontsize=None):
    """Caixa de texto padrao (chi2, mu, sigma_eff, ...) no tamanho e estilo unico usado em todos os plots de fit."""
    fs = (fontsize or FIT_FONTSIZE)["text"]
    ax.text(x, y, text, transform=ax.transAxes, fontsize=fs,
            verticalalignment=va, horizontalalignment=ha,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="black"))


CONTROL_RC = {
    "font.family": ["TeX Gyre Termes", "DejaVu Serif", "serif"], "mathtext.fontset": "stix",
    "axes.labelsize": 30, "xtick.labelsize": 26, "ytick.labelsize": 26, "legend.fontsize": 24,
    "axes.linewidth": 2.5, "axes.edgecolor": "black",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 2.0, "ytick.major.width": 2.0, "xtick.minor.width": 1.5, "ytick.minor.width": 1.5,
}
CONTROL_COMPONENT_STYLES = [
    ("#1f4fd8", "--"), ("#e6ac00", "-."), ("#d62728", ":"), ("#a67c00", "--"),
]
CONTROL_FILL_ALPHA = 0.18


def _control_y_top(counts, log, n_text_lines, fontsize, ax_height_in=7.0):
    """Topo do eixo y com folga pra caixa de texto/legenda nao cobrir os pontos (mesma conta do
    FINAL_FIT/final_fit/plots.py::_y_top)."""
    top = float((counts + np.sqrt(counts)).max()) if len(counts) else 1.0
    f = min(0.6, n_text_lines * fontsize * 1.35 / 72.0 / ax_height_in)
    if log:
        span = max(float(np.log10(max(top, 0.5) / 0.5)), 0.0)
        h = (f * span + 0.15) / (1.0 - f)
        return top * 10 ** max(h, 1.0)
    return top / max(1.0 - f - 0.06, 0.3)


def plot_fit_control(out_path, data, x_range, n_bins, total_fn, components, stats_lines,
                     title=None, data_label="MC", total_label="Total fit",
                     xlabel=r"Mass [GeV/$c^2$]", stats_loc="upper left", weights=None, channel=None):
    """PDF de controle de um fit (2 paginas: linear e log)."""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch

    data = np.asarray(data, dtype=float)
    counts, edges = np.histogram(data, bins=n_bins, range=x_range, weights=weights)
    sumw2 = counts if weights is None else np.histogram(data, bins=n_bins, range=x_range,
                                                        weights=np.asarray(weights) ** 2)[0]
    centers, bin_w = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    x = np.linspace(x_range[0], x_range[1], 1000)
    total = np.asarray(total_fn(x)) * bin_w
    model_c = np.asarray(total_fn(centers)) * bin_w
    comp_curves = [np.asarray(c["fn"](x)) * bin_w for c in components]
    k_w = 1.0 if weights is None else float((np.asarray(weights) ** 2).sum() / max(np.asarray(weights).sum(), 1e-12))
    err_pull = np.sqrt(np.maximum(model_c, 1e-9) * k_w)
    pull = np.where(model_c > 0, (counts - model_c) / err_pull, 0.0)

    box_fs, legend_fs = 26, 24
    n_legend = len(components) + 2
    right = stats_loc == "upper right"
    style = hep.style.LHCb2 if hep is not None else {}
    with plt.style.context(style), plt.rc_context(CONTROL_RC), PdfPages(out_path) as pdf:
        for log in (False, True):
            fig = plt.figure(figsize=(14, 12))
            gs = fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.05)
            ax, axp = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

            ax.errorbar(centers, counts, yerr=np.sqrt(sumw2), xerr=bin_w / 2, fmt="o", color="black",
                        markersize=5, elinewidth=1.5, capsize=0, label=data_label, zorder=10)
            ax.plot(x, total, color=FIT_COLOR["total"], lw=3.5, label=total_label, zorder=8)
            for i, (c, y) in enumerate(zip(components, comp_curves)):
                color, ls = CONTROL_COMPONENT_STYLES[i % len(CONTROL_COMPONENT_STYLES)]
                color = c.get("color", color)
                if c.get("fill"):
                    ax.fill_between(x, 1e-3 if log else 0.0, y, color=color, alpha=CONTROL_FILL_ALPHA, lw=0, zorder=4)
                ax.plot(x, y, color=color, ls=ls, lw=2.8, label=c["label"], zorder=6)

            ax.set_xlim(x_range)
            y_top = _control_y_top(counts, log, max(len(stats_lines), n_legend), box_fs)
            if log:
                ax.set_yscale("log")
                ax.set_ylim(0.5, y_top)
            else:
                ax.set_ylim(0, y_top)
            ax.set_ylabel(rf"Candidates / ({bin_w * 1e3:.1f} MeV/$c^2$)")
            ax.tick_params(labelbottom=False)
            header(ax, channel, data=data_label.strip().lower() not in ("mc", "simulation"), fontsize=32)

            ax.text(0.965 if right else 0.035, 0.95, "\n".join(stats_lines), transform=ax.transAxes,
                    va="top", ha="right" if right else "left", fontsize=box_fs, linespacing=1.35,
                    bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="black", alpha=0.9),
                    zorder=20)
            handles, names = ax.get_legend_handles_labels()
            filled = {c["label"] for c in components if c.get("fill")}
            handles = [Patch(facecolor=to_rgba(h.get_color(), CONTROL_FILL_ALPHA + 0.25), edgecolor=h.get_color(),
                             lw=2.5, ls=h.get_linestyle()) if n in filled else h for h, n in zip(handles, names)]
            order = sorted(range(len(names)), key=lambda i: names[i] != data_label)
            handles, names = [handles[i] for i in order], [names[i] for i in order]
            ax.legend(handles, names, loc="upper left" if right else "upper right", fontsize=legend_fs,
                      frameon=False)

            axp.bar(centers, pull, width=bin_w, color=np.where(np.abs(pull) > 3, "#d62728", "black"),
                    edgecolor="none")
            axp.axhline(0, color="black", lw=1.5)
            for yv in (-3, 3):
                axp.axhline(yv, color="#d62728", ls="--", lw=1.2)
            axp.set_xlim(x_range)
            axp.set_ylim(-5, 5)
            axp.set_yticks([-3, 0, 3])
            axp.tick_params(axis="both", labelsize=20)
            axp.set_ylabel("Pull", fontsize=22)
            axp.set_xlabel(xlabel)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return out_path


FS = 40
COLORS = {"data": "black", "total": "black", "signal": "#1f4fd8", "sideband": "#d62728", "comb": "#d62728",
          "peaking": "#e6ac00", "loose": "black", "tight": "#7d3c98", "window": "#9ec5ff", "cut": "#d62728"}
PEAK_COLORS = ["#e6ac00", "#a67c00", "#ffd24d"]
SIGNAL_PART_COLORS = ["#0b2a6b", "#4f8ff7", "#00a3c4"]


def apply_lhcb_style():
    """Estilo dos notebooks: mplhep LHCb2, fontes grandes (FS = 40)."""
    global _STYLE_APPLIED
    if hep is not None:
        hep.style.use("LHCb2")
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS + 2, "axes.titlesize": FS, "xtick.labelsize": FS - 4,
                         "ytick.labelsize": FS - 4, "legend.fontsize": FS - 6, "legend.title_fontsize": FS - 6,
                         "figure.autolayout": False})
    _STYLE_APPLIED = True


@functools.lru_cache(maxsize=None)
def _has_font(name):
    from matplotlib import font_manager
    return any(f.name == name for f in font_manager.fontManager.ttflist)


def header(ax, channel=None, data=True, fontsize=FS):
    """'LHCb unofficial' (com dado) ou 'LHCb Simulation' (so MC) acima do quadro, a esquerda; o decaimento a direita.
    O sufixo e ancorado no texto 'LHCb' na hora de desenhar: nao encavala quando o layout muda depois."""
    fs = fontsize - 4
    font = {"fontname": "TeX Gyre Termes"} if _has_font("TeX Gyre Termes") else {}
    t = ax.text(0.0, 1.01, "LHCb", transform=ax.transAxes, ha="left", va="bottom", fontsize=fs, **font)
    ax.annotate("unofficial" if data else "Simulation", xy=(1.0, 0.0), xycoords=t, xytext=(0.3 * fs, 0.0),
                textcoords="offset points", ha="left", va="bottom", fontsize=0.78 * fs, **font)
    if channel is not None:
        from . import channels as chreg
        ax.text(1.0, 1.01, chreg.get(channel).decay_latex, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=fontsize - 2)


def grid_header(fig, channel=None, data=True, fontsize=FS):
    """header() numa grade de paineis: 'LHCb unofficial/Simulation' sobre o painel do canto superior esquerdo e o
    decaimento sobre o do canto superior direito (no lugar de um suptitle)."""
    axs = [a for a in fig.axes if a.get_visible() and a.get_label() != "<colorbar>" and a.axison]
    if not axs:
        return
    top = max(a.get_position().y1 for a in axs)
    row = sorted((a for a in axs if abs(a.get_position().y1 - top) < 1e-3), key=lambda a: a.get_position().x0)
    header(row[0], None, data, fontsize)
    if channel is not None:
        from . import channels as chreg
        row[-1].text(1.0, 1.01, chreg.get(channel).decay_latex, transform=row[-1].transAxes, ha="right",
                     va="bottom", fontsize=fontsize - 2)


def chi2_note(ax, chi2_ndf, fontsize=FS):
    ax.text(0.03, 0.96, rf"$\chi^2$/ndf = {chi2_ndf:.2f}", transform=ax.transAxes, ha="left", va="top",
            fontsize=fontsize - 4)


def bin_ylabel(width_mev, unit="MeV/$c^2$"):
    return f"Candidates / ({width_mev:g} {unit})"


LEG_LOCS = ("upper right", "upper left", "upper center")
MAP_LOCS = ("upper right", "upper left", "lower right", "lower left", "center right")


def wall(ax, x, **kw):
    """Linha vertical que a legenda nunca pode cobrir (corte escolhido)."""
    ax.axvline(x, gid="wall", **kw)


def legend(ax, log=False, fixed=False, **kw):
    """Legenda com posicao escolhida no finish(): o canto com menos curva embaixo; o eixo y sobe o necessario."""
    ax._leg = (log, fixed, kw)
    ax.legend(**kw)


def note(ax, text, fontsize=FS - 4):
    ax._notes = getattr(ax, "_notes", []) + [ax.text(0.03, 0.96, text, transform=ax.transAxes, ha="left", va="top",
                                                     fontsize=fontsize)]


def chi2_text(x):
    return rf"$\chi^2/\mathrm{{ndf}}$ = {x:.2f}"


def _artist_points(ax):
    from matplotlib.collections import QuadMesh

    pts, walls = [], []
    for a in list(ax.lines) + list(ax.patches) + list(ax.collections):
        if a.get_gid() == "free" or not a.get_visible() or isinstance(a, QuadMesh):
            continue
        tr = a.get_transform()
        for p in (a.get_paths() if hasattr(a, "get_paths") else [a.get_path()]):
            if len(p.vertices) == 0:
                continue
            for xy in tr.transform_path(p).to_polygons(closed_only=False):
                xy = xy[np.isfinite(xy).all(1)]
                if len(xy) > 1:
                    s = np.linspace(0.0, 1.0, 25)[None, :, None]
                    xy = (xy[:-1, None, :] + s * np.diff(xy, axis=0)[:, None, :]).reshape(-1, 2)
                (walls if a.get_gid() == "wall" else pts).append(xy)
    inv = ax.transAxes.inverted()
    return [inv.transform(np.vstack(x)) if x else np.zeros((0, 2)) for x in (pts, walls)]


def _below(p, b, m):
    return p[(p[:, 0] > max(b.x0 - m, 0.0)) & (p[:, 0] < min(b.x1 + m, 1.0))]


def _need(pts, b, m):
    f = _below(pts, b, m)[:, 1]
    f = f[(f >= 0.0) & (f <= 1.05)]
    if not len(f):
        return 1.0
    return max(1.0, f.max() / (b.y0 - m)) if b.y0 - m > 0.05 else 1e3


def _place(ax, renderer, m=0.02):
    log, fixed, kw = ax._leg
    pts, walls = _artist_points(ax)
    inv = ax.transAxes.inverted()
    notes = [t.get_window_extent(renderer).transformed(inv) for t in getattr(ax, "_notes", [])]
    lo, hi = ax.get_ylim()
    best = None
    for loc in (MAP_LOCS if fixed else LEG_LOCS):
        b = ax.legend(loc=loc, **kw).get_window_extent(renderer).transformed(inv)
        under, wl = _below(pts, b, m), _below(walls, b, m)
        hit = bool(((wl[:, 1] > b.y0 - m) & (wl[:, 1] < b.y1 + m)).any()) or any(b.overlaps(nb) for nb in notes)
        if fixed:
            cost = 1e6 * hit + int(((under[:, 1] > b.y0 - m) & (under[:, 1] < b.y1 + m)).sum())
        else:
            cost = 1e6 * hit + max([_need(pts, b, m)] + [_need(pts, nb, m) for nb in notes])
        if best is None or cost < best[0] - 1e-9:
            best = (cost, loc)
    ax.legend(loc=best[1], **kw)
    if not fixed and 1.0 < best[0] < 1e3:
        k = min(best[0] * 1.02, 2.5)
        ax.set_ylim(lo, float(np.exp(np.log(lo) + k * np.log(hi / lo))) if log else lo + (hi - lo) * k)


def finish(fig, pdf=None, path=None):
    """Posiciona as legendas (legend()) e grava a figura (numa pagina de `pdf` ou em `path`)."""
    fig.tight_layout()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        if hasattr(ax, "_leg"):
            _place(ax, r)
    fig.tight_layout()
    if pdf is not None:
        pdf.savefig(fig)
    if path is not None:
        fig.savefig(path)
    plt.close(fig)


def count_axis(ax, ymax, label):
    """Eixo y de contagens: com ymax >= 1e4 o fator 10^p vai para o rotulo."""
    from matplotlib.ticker import FuncFormatter

    if ymax >= 1e4:
        p = 3 * int(np.log10(ymax) // 3)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _, p=p: f"{y / 10 ** p:g}"))
        label = rf"$10^{{{p}}}$ " + label
    ax.set_ylabel(label)
