"""sPlot por bloco de run e correcao do MC de sinal, no nivel pre-MVA (configs/splot/splot.yaml).

  1. blocos de run (utils_selections/runblocks.py): cada amostra de MC com o periodo dela no dado;
  2. em cada bloco: forma do sinal no MC do bloco, fit de massa do dado (fits/mass_model.yaml) e sWeights;
  3. correcao do MC (utils_selections/mccorr.py), sem PID: UM GBReweighter por bloco com todas as variaveis juntas
     (nLongTracks + Dalitz + cinematica + vertice + variaveis do MVA), alvo = dado sWeighted; 30% de TESTE por bloco;
     hiperparametros do Optuna (um conjunto por canal) nos outros 70%; producao em 2 folds sobre todos os eventos:
       w_mc (MVA), w_mc_alt (sistematica), w_acc (nLongTracks + cinematica/vertice do B, sem Dalitz: eficiencia);
  4. fechamento no TESTE (classificador fixo, AUC com os sWeights com sinal, bootstrap) para MC sem correcao,
     correcao antiga (refeita nos mesmos 70%) e nova; diagnostico (importancia, eventos de score alto); validacao.

Saidas:
  <data_root>/<CH>/SPLOT/sweights_<CH>__<amostra>.root    por arquivo de dado, linha a linha com a entrada:
                                                          entry, in_fit_range, block, sw_sig, sw_comb, sw_xf_<SRC>
  <data_root>/<CH>/SPLOT/mc_weights_<CH>__<amostra>.root  por arquivo de MC, linha a linha com a entrada:
                                                          entry, in_fit_range, w_mc, w_acc, w_mc_alt, w_mc_old, w_nlt
  RESULTS_<CH>/SPLOT/splot_summary_<CH>.yaml              blocos, fits, sWeights, correcao, fechamento e chi2
  RESULTS_<CH>/SPLOT/*.pdf, blocks/*.pdf, validation/     plots; optuna/optuna_<CH>.sqlite = estudo do Optuna
"""

import datetime
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

from . import channels as chreg
from . import datasets

DEFAULT_CONFIG = os.path.join(datasets.FINAL_DIR, "configs", "splot", "splot.yaml")
TREE = "DecayTree"


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as f:
        return yaml.safe_load(f) or {}


# ------------------------------------------------------------------------------------------------- variaveis

def _pointing(d):
    """Pointing da nota: p_T do B em relacao a direcao de voo (PV -> DV) / (ele + soma dos p_T das filhas na mesma
    direcao)."""
    fx, fy, fz = (np.asarray(d[f"B_END_V{a}"], float) - np.asarray(d[f"B_V{a}_OWNPV"], float) for a in "XYZ")
    norm = np.sqrt(fx ** 2 + fy ** 2 + fz ** 2)
    ux, uy, uz = fx / norm, fy / norm, fz / norm

    def pt_along(p):
        px, py, pz = (np.asarray(d[f"{p}_P{a}"], float) for a in "XYZ")
        return np.sqrt((py * uz - pz * uy) ** 2 + (pz * ux - px * uz) ** 2 + (px * uy - py * ux) ** 2)
    pt_b = pt_along("B")
    return pt_b / (pt_b + sum(pt_along(f"p{i}") for i in (1, 2, 3)))


ENGINEERED = {
    "Pointing_PT": ([f"B_END_V{a}" for a in "XYZ"] + [f"B_V{a}_OWNPV" for a in "XYZ"]
                    + [f"{p}_P{a}" for p in ("B", "p1", "p2", "p3") for a in "XYZ"], _pointing),
    "B_PTMEAN": (["B_SUMPT"], lambda d: np.asarray(d["B_SUMPT"], float) / 3.0),
    "ipownpvsum": ([f"p{i}_IP_OWNPV" for i in (1, 2, 3)],
                   lambda d: sum(np.asarray(d[f"p{i}_IP_OWNPV"], float) for i in (1, 2, 3))),
    "min_ipchi2": ([f"p{i}_IPCHI2_OWNPV" for i in (1, 2, 3)],
                   lambda d: np.min([np.asarray(d[f"p{i}_IPCHI2_OWNPV"], float) for i in (1, 2, 3)], axis=0)),
    "LOG_FDCHI2": (["B_FDCHI2_OWNPV"], lambda d: np.log10(np.maximum(np.asarray(d["B_FDCHI2_OWNPV"], float), 1e-3))),
    "LOG_MIN_IPCHI2": ([f"p{i}_IPCHI2_OWNPV" for i in (1, 2, 3)],
                       lambda d: np.log10(np.maximum(np.min([np.asarray(d[f"p{i}_IPCHI2_OWNPV"], float)
                                                             for i in (1, 2, 3)], axis=0), 1e-3))),
    "MIN_PT": ([f"p{i}_PT" for i in (1, 2, 3)],
               lambda d: np.min([np.asarray(d[f"p{i}_PT"], float) for i in (1, 2, 3)], axis=0)),
    "MAX_GHOST": ([f"p{i}_TRGHOSTPROB" for i in (1, 2, 3)],
                  lambda d: np.max([np.asarray(d[f"p{i}_TRGHOSTPROB"], float) for i in (1, 2, 3)], axis=0)),
    "LOG_1M_DIRA": (["B_DIRA_OWNPV"],
                    lambda d: np.log10(np.clip(1.0 - np.asarray(d["B_DIRA_OWNPV"], float), 1e-12, None))),
}
DALITZ_VARS =("DP_S12", "DP_S13", "DP_S23", "DP_SLOW", "DP_SHIGH", "SQDP_M", "SQDP_TH")


def _raw(name):
    if name in DALITZ_VARS:
        return []
    return ENGINEERED[name][0] if name in ENGINEERED else [name]


def _tr(x, how):
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if how == "log10":
            return np.where(x > 0, np.log10(x), np.nan)
        if how == "1m_log10":
            return np.where(1 - x > 0, np.log10(1 - x), np.nan)
        if how == "gev":
            return x / 1000.0
    return x


_PID_RE = __import__("re").compile(r"(PROBNN|(^|_)PID(_|[A-Z]|$)|PIDK|PIDP|PIDE|PIDMU|RICH|MUONLL|ISMUON)", __import__("re").I)


def _check_no_pid(groups):
    """Parte C: nenhuma variavel de PID na correcao do MC nem nas entradas do MVA (sem PIDCalib nesta etapa)."""
    bad = {g: [n for n in names if _PID_RE.search(str(n))] for g, names in groups.items()}
    bad = {g: v for g, v in bad.items() if v}
    if bad:
        raise RuntimeError(f"variavel de PID na correcao do MC / no MVA: {bad} -- a correcao de PID (PIDCalib2) nao "
                           f"existe nesta etapa; tire essas variaveis (configs/splot/splot.yaml, MVA/mva.yaml)")


def n_eff(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if (w ** 2).sum() > 0 else 0.0


def mva_features(cfg):
    """Variaveis do BDT (features do MVA/mva.yaml apontado por mva_config)."""
    mva_cfg = cfg.get("mva_config")
    if not mva_cfg:
        return []
    path = mva_cfg if os.path.isabs(mva_cfg) else os.path.normpath(os.path.join(datasets.FINAL_DIR, mva_cfg))
    if not os.path.exists(path):
        raise FileNotFoundError(f"splot.yaml: mva_config = {path} nao existe")
    with open(path) as f:
        return list((yaml.safe_load(f) or {}).get("features") or {})


def _read_file(path, branches, mass, lo, hi, decomp):
    import uproot
    parts, start = [], 0
    with uproot.open(path) as f:
        t = f[TREE]
        n_entries = int(t.num_entries)
        for arr in t.iterate(branches, library="np", step_size="300 MB", decompression_executor=decomp,
                             interpretation_executor=decomp):
            m = arr[mass]
            sel = (m > lo) & (m < hi)
            part = {b: np.asarray(arr[b])[sel] for b in branches}
            part["_entry"] = np.arange(start, start + len(m), dtype=np.int64)[sel]
            parts.append(part)
            start += len(m)
    if not parts:
        return {b: np.array([], dtype=np.int64 if b == "_entry" else float) for b in list(branches) + ["_entry"]}, 0
    return {b: np.concatenate([p[b] for p in parts]) for b in list(branches) + ["_entry"]}, n_entries


def _read(files, branches, mass, lo, hi, threads):
    """{branch: array} dos candidatos com a massa em ]lo, hi[ de todos os arquivos (lidos ao mesmo tempo), com
    "_file" e "_entry"; e o numero de linhas de cada arquivo."""
    decomp = ThreadPoolExecutor(max(1, int(threads)))
    with ThreadPoolExecutor(max(1, len(files))) as pool:
        res = list(pool.map(lambda p: _read_file(p, branches, mass, lo, hi, decomp), files))
    decomp.shutdown()
    out = {b: np.concatenate([r[0][b] for r in res]) for b in list(branches) + ["_entry"]}
    out["_file"] = np.concatenate([np.full(len(r[0]["_entry"]), i, dtype=np.int64) for i, r in enumerate(res)])
    return out, [r[1] for r in res]


def _add_derived(cols, names, channel, dcfg):
    from . import dalitz as dz
    for n in names:
        if n in ENGINEERED and n not in cols:
            cols[n] = np.asarray(ENGINEERED[n][1](cols), float)
    cols.update(dz.momentum_variables(cols, channel, dcfg))


# ------------------------------------------------------------------------------------------------------ plots

FS = 40
C_DATA, C_MC, C_MC_EDGE, C_CORR, C_RATIO0 = "black", "#9ec5ff", "#5b8def", "#0b1d51", "#5b8def"
C_VK = "#ff7f00"
C_SPECIES = {"sig": "#1f4fd8", "comb": "#d62728"}
C_XF = ["#e6ac00", "#a67c00", "#ffd24d", "#c98a00"]
C_BLOCKS = ["#1f4fd8", "#ff7f00", "#2ca02c", "#9467bd", "#e377c2", "#17becf", "#8c564b", "#bcbd22"]
LIM_PULL = 4.8
PLOT_RC = {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
           "axes.linewidth": 2.5, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
           "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True,
           "xtick.major.size": 12, "ytick.major.size": 12, "xtick.minor.size": 6, "ytick.minor.size": 6,
           "xtick.major.width": 2.0, "ytick.major.width": 2.0, "xtick.labelsize": FS - 4,
           "ytick.labelsize": FS - 4, "axes.labelsize": FS, "legend.fontsize": FS - 8, "legend.frameon": False,
           "axes.grid": False, "axes.formatter.useoffset": False, "figure.max_open_warning": 0}


def _header(ax, ch, fs=FS, data=True):
    from .plotting import header
    header(ax, ch, data=data, fontsize=fs)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _styled(fn):
    import functools

    @functools.wraps(fn)
    def wrap(*args, **kw):
        with _plt().rc_context(PLOT_RC):
            return fn(*args, **kw)
    return wrap


def _species_label(s):
    return {"sig": "Signal", "comb": "Combinatorial"}.get(s, f"Cross-feed {s[3:]}")


def _species_colors(species):
    xf = iter(C_XF)
    return {s: C_SPECIES.get(s) or next(xf) for s in species}


def _sweight_curves(res, N, V, n=1500):
    model = res.model
    g = np.linspace(model.lo, model.hi, n)
    Pg = model.shapes(g, res.shape())
    return g, V @ (Pg / (N @ Pg))


def _headroom(ax, frac=0.45):
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y, hi_y + frac / (1 - frac) * (hi_y - lo_y))


@_styled
def _plot_weights(path, res, N, V, w_sig, ch):
    """Pagina 1: sWeight de cada especie x massa. Pagina 2: distribuicao do sw_sig."""
    plt = _plt()
    from matplotlib.backends.backend_pdf import PdfPages

    model = res.model
    cols = _species_colors(model.species)
    with PdfPages(path) as pdf:
        g, swg = _sweight_curves(res, N, V)
        fig, ax = plt.subplots(figsize=(16, 13))
        for i, s in enumerate(model.species):
            ax.plot(g, swg[i], color=cols[s], lw=4.5, label=_species_label(s))
        ax.plot(g, swg.sum(0), color="black", ls=":", lw=3.5, label="Sum")
        ax.axhline(0, color="black", lw=1.5)
        ax.set_xlim(model.lo, model.hi)
        _headroom(ax)
        ax.set_xlabel(chreg.get(ch).mass_label() + r" [MeV/$c^2$]")
        ax.set_ylabel("sWeight")
        ax.legend(loc="upper center", ncol=2)
        _header(ax, ch)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(16, 13))
        h, ed = np.histogram(w_sig, 80)
        ax.stairs(h, ed, color=C_SPECIES["sig"], lw=0, fill=True, alpha=0.3)
        ax.stairs(h, ed, color=C_SPECIES["sig"], lw=3.5)
        ax.axvline(0, color="black", lw=1.5)
        ax.set_xlim(ed[0], ed[-1])
        ax.set_ylim(0, 1.55 * h.max())
        ax.set_xlabel("Signal sWeight")
        ax.set_ylabel("Candidates")
        ax.text(0.96, 0.95, "\n".join([f"Negative: {100 * (w_sig < 0).mean():.1f}%",
                                       rf"$\Sigma\, sw_{{sig}}$ = {w_sig.sum():,.0f}",
                                       rf"$N_{{eff}}$ = {n_eff(w_sig):,.0f}"]),
                transform=ax.transAxes, va="top", ha="right", fontsize=FS - 6)
        _header(ax, ch)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    return path


@_styled
def _plot_runs(path, runs, block_of, blocks, ch):
    plt = _plt()
    order = list(blocks) + [""]
    fig, ax = plt.subplots(figsize=(32, 13))
    peak = 1
    for i, b in enumerate(order):
        r = runs[block_of == b]
        if not len(r):
            continue
        u, n = np.unique(r, return_counts=True)
        peak = max(peak, n.max())
        ax.plot(u, n, "o", ms=9, color=C_BLOCKS[i % len(C_BLOCKS)] if b else "black",
                label=b or "Outside the blocks")
    ax.set_ylim(0, 1.4 * peak)
    ax.set_xlabel("Run number")
    ax.set_ylabel("Candidates / run")
    ax.legend(markerscale=2, ncol=len(order), loc="upper center")
    _header(ax, ch)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


@_styled
def _plot_sweights_species(path, fits, blocks, ch):
    """sWeight de cada especie x massa (sinal, combinatorio, peakings) e a soma, um painel por bloco."""
    from . import runblocks
    plt = _plt()
    fig, axes = plt.subplots(1, len(fits), figsize=(17 * len(fits), 14), sharey=True, squeeze=False)
    for ax, (b, F) in zip(axes[0], fits.items()):
        res = F["res"]
        g, swg = _sweight_curves(res, F["N"], F["V"])
        cols = _species_colors(res.model.species)
        for k, s in enumerate(res.model.species):
            ax.plot(g, swg[k], lw=4.5, color=cols[s], label=_species_label(s))
        ax.plot(g, swg.sum(0), lw=3.5, ls=":", color="black", label="Sum")
        ax.axhline(0, color="black", lw=1.5)
        ax.set_xlim(res.model.lo, res.model.hi)
        ax.set_xlabel(chreg.get(ch).mass_label() + r" [MeV/$c^2$]")
        ax.text(0.97, 0.04, runblocks.label(b, blocks), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FS - 6)
    _headroom(axes[0, 0])
    axes[0, 0].set_ylabel("sWeight")
    for ax in axes[0]:
        ax.legend(loc="upper center", ncol=2)
        _header(ax, ch)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


@_styled
def _plot_nlt(path, nlt, ch):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(18, 13))
    for i, (b, (edges, ratio)) in enumerate(nlt.items()):
        ax.stairs(ratio, edges, lw=4.5, color=C_BLOCKS[i % len(C_BLOCKS)], label=b)
    ax.axhline(1, color="black", ls="--", lw=2)
    lo_r, hi_r = min(r.min() for _, r in nlt.values()), max(r.max() for _, r in nlt.values())
    pad = 0.1 * (hi_r - lo_r) if hi_r > lo_r else 0.1
    ax.set_ylim(lo_r - pad, hi_r + 5 * pad)
    ax.set_xlabel("nLongTracks")
    ax.set_ylabel(r"$w_{nLT}$ = data / MC")
    ax.legend(loc="upper center", ncol=len(nlt))
    _header(ax, ch)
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


def _plot_sdp(path, xm, xd, w_d, w_before, w_after, ch, dcfg):
    """Dado / MC no SDP antes (w_nLT) e depois (w_mc) da correcao, e o pull depois (layout dos Dalitz do pipeline)."""
    from . import dalitz as dz
    plt = _plt()
    layout = dz.channel_layout(ch, dcfg)
    (_, _, _, _), (_, _, xl_s, yl_s) = dz.dalitz_axes(layout, ch)
    rs = dz.square_ranges(layout)
    nb = dz.bins_pair(dcfg.get("bins_sq_splot", [50, 50]))
    nb = (nb[0], max(1, nb[1] // 2)) if layout[1] else nb
    em, et = np.linspace(*rs[0], nb[0] + 1), np.linspace(*rs[1], nb[1] + 1)
    r_b, _, c_b = _sdp_maps(xm, xd, w_d, w_before, em, et)
    r_a, p_a, c_a = _sdp_maps(xm, xd, w_d, w_after, em, et)
    with dz.style_or_plain():
        fig, axes = plt.subplots(1, 3, figsize=(48, 15))
        for ax, (mm, kw, cbl) in zip(axes, (
                (r_b, dict(cmap="RdBu_r", vmin=0, vmax=2), rf"Data / MC, $w_{{nLT}}$ ($\chi^2$/ndf = {c_b:.1f})"),
                (r_a, dict(cmap="RdBu_r", vmin=0, vmax=2), rf"Data / MC, $w_{{final}}$ ($\chi^2$/ndf = {c_a:.1f})"),
                (p_a, dict(cmap="PuOr", vmin=-4, vmax=4), r"(Data $-$ MC) / $\sigma$, $w_{final}$"))):
            mesh = ax.pcolormesh(em, et, mm.T, **kw)
            cb = plt.colorbar(mesh, ax=ax)
            cb.ax.tick_params(labelsize=40)
            cb.set_label(cbl, fontsize=40)
            ax.set_xlabel(xl_s, fontsize=40)
            ax.set_ylabel(yl_s, fontsize=40)
            dz.style_axes(ax, "square", layout, ch, dcfg, 40)
        fig.tight_layout()
        from .plotting import grid_header
        grid_header(fig, ch, fontsize=44)
        fig.savefig(path)
        plt.close(fig)
    return path, {"before": c_b, "after": c_a}


CLOSURE_STAGES = {"uncorrected": ("MC uncorrected", C_RATIO0), "w_nlt": (r"MC $\times\, w_{nLT}$", C_VK),
                  "new": (r"MC $\times\, w_{final}$", C_CORR)}


@_styled
def _plot_roc(path, test, blocks, ch):
    """ROC do fechamento no conjunto de TESTE: MC sem correcao, x w_nLT e x w_final."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(16, 16))
    for k, r in test.items():
        lab, col = CLOSURE_STAGES[k]
        err = f" $\\pm$ {r['auc_err']:.3f}" if r.get("auc_err") is not None else ""
        ax.plot(r["fpr"], r["tpr"], lw=5, color=col, label=f"{lab}: AUC = {r['auc']:.3f}{err}")
    ax.plot([0, 1], [0, 1], color="black", ls="--", lw=2.5, label="AUC = 0.5 (MC = data)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)
    ax.set_xlabel("MC classified as data")
    ax.set_ylabel("Data classified as data")
    ax.legend(loc="lower right", fontsize=FS - 12)
    _header(ax, ch)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


@_styled
def _plot_weight_dist(path, w_nlt, w_final, ch):
    """Distribuicao dos pesos do MC, todos os blocos juntos (media 1)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(18, 13))
    top = float(np.quantile(w_final, 0.999)) * 1.05
    e = np.linspace(0, max(top, 2.0), 100)
    peak = 1.0
    for w, lab, col in ((w_nlt, r"$w_{nLT}$", C_VK), (w_final, r"$w_{final}$", C_CORR)):
        h = np.histogram(np.clip(w, 0, e[-1]), e)[0]
        peak = max(peak, float(h.max()))
        ax.stairs(h, e, lw=4.5, color=col,
                  label=rf"{lab}: $N_{{eff}}$ = {n_eff(w):,.0f} / {len(w):,}, max = {w.max():.1f}")
    ax.axvline(1, color="black", ls="--", lw=2)
    ax.set_xlim(e[0], e[-1])
    ax.set_ylim(0, 1.45 * peak)
    ax.set_xlabel("MC weight (mean 1)")
    ax.set_ylabel("MC candidates")
    ax.legend(loc="upper right", fontsize=FS - 10)
    _header(ax, ch, data=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


@_styled
def _plot_closure_diag(path, test, tops, cols_d, w_d, cols_m, w_m, mass_d, labels, ch):
    """Importancia de cada variavel no classificador de fechamento (queda de |AUC - 0.5| ao embaralhar a variavel) e,
    para os eventos de dado acima do corte da ROC perto da origem, onde eles ficam."""
    plt = _plt()
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        imp = {k: r.get("importance") or {} for k, r in test.items() if r.get("importance")}
        if imp:
            names = list(dict.fromkeys(n for d in imp.values() for n in list(d)[:15]))
            fig, ax = plt.subplots(figsize=(24, 1.2 * len(names) + 4))
            for i, (k, d) in enumerate(imp.items()):
                ys = np.arange(len(names)) + (i - 0.5) * 0.38
                ax.barh(ys, [d.get(n, 0.0) for n in names], height=0.36, color=CLOSURE_STAGES[k][1],
                        label=CLOSURE_STAGES[k][0])
            ax.set_yticks(np.arange(len(names)))
            ax.set_yticklabels([labels.get(n, n) for n in names], fontsize=FS - 10)
            ax.invert_yaxis()
            ax.set_xlabel(r"Drop of $|$AUC $-$ 0.5$|$ when shuffled")
            ax.legend(loc="lower right")
            _header(ax, ch)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
        for k, rep in tops.items():
            rows = rep["variables"][:6]
            if not rows:
                continue
            top = np.zeros(len(w_d), bool)
            top[test[k]["top"]["data_index"]] = True
            fig, axes = plt.subplots(2, 4, figsize=(60, 28))
            for ax, row in zip(axes.flat, rows + [{"variable": "_mass"}]):
                n = row["variable"]
                xd = np.asarray(mass_d if n == "_mass" else cols_d[n], float)
                ok = np.isfinite(xd)
                lo, hi = np.percentile(xd[ok], [0.5, 99.5])
                e = np.linspace(lo, hi, 41)
                hd = np.histogram(xd[ok], e, weights=None if n == "_mass" else w_d[ok])[0]
                ht = np.histogram(xd[ok & top], e)[0]
                ax.stairs(hd / max(hd.sum(), 1e-12), e, color="black", lw=3.5,
                          label="Data, all (no weight)" if n == "_mass" else "Data (sWeighted, all)")
                ax.stairs(ht / max(ht.sum(), 1e-12), e, color=C_SPECIES["comb"], lw=3.5, fill=True, alpha=0.35,
                          label=f"Data with score > cut (FPR {100 * test[k]['top']['fpr']:.0f}%)")
                if n != "_mass":
                    xm = np.asarray(cols_m[n], float)
                    okm = np.isfinite(xm)
                    hm = np.histogram(xm[okm], e, weights=w_m[k][okm])[0]
                    ax.stairs(hm / max(hm.sum(), 1e-12), e, color=CLOSURE_STAGES[k][1], lw=3.5, ls="--",
                              label="MC (weighted)")
                    ax.text(0.97, 0.95, f"KS(top, MC) = {row['ks_top_vs_mc']:.3f}", transform=ax.transAxes,
                            ha="right", va="top", fontsize=FS - 8)
                else:
                    ax.text(0.97, 0.95, f"sw < 0: {100 * (rep['negative_sweight_fraction'] or 0):.0f}%",
                            transform=ax.transAxes, ha="right", va="top", fontsize=FS - 8)
                _headroom(ax, 0.35)
                ax.set_xlabel(labels.get(n, "B mass [MeV]" if n == "_mass" else n))
                _header(ax, ch)
            for ax in list(axes.flat)[len(rows) + 1:]:
                ax.set_axis_off()
            axes.flat[0].legend(loc="upper left", fontsize=FS - 14, title=f"{CLOSURE_STAGES[k][0]}, test set",
                                title_fontsize=FS - 14)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return path


@_styled
def _plot_optuna(path, opt, ch):
    plt = _plt()
    tr = opt["trials"]
    x = [t["number"] for t in tr]
    y = [t["value"] for t in tr]
    fig, ax = plt.subplots(figsize=(20, 13))
    ax.plot(x, y, "o", ms=13, color=C_RATIO0, label="Trial")
    ax.plot(x, np.minimum.accumulate(y), lw=4.5, color=C_CORR, label="Best so far")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Optuna objective")
    _headroom(ax, 0.4)
    b = opt["best"]["params"]
    ax.legend(loc="upper right", title="\n".join(f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}"
                                                   for k, v in b.items()), title_fontsize=FS - 14)
    _header(ax, ch)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _edges(x_d, x_m, rng, n_bins):
    """Bins da variavel: plot_range do splot.yaml ou 0.5-99.5% de dado + MC; variavel inteira com as bordas no meio
    dos inteiros."""
    allv = np.concatenate([x_d[np.isfinite(x_d)], x_m[np.isfinite(x_m)]])
    lo, hi = rng or np.percentile(allv, [0.5, 99.5])
    sample = allv[:: max(1, len(allv) // 20000)]
    if len(sample) and np.all(sample == np.round(sample)):
        step = max(1, int(np.ceil((hi - lo + 1) / n_bins)))
        return np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 0.5 + step, step)
    return np.linspace(float(lo), float(hi), int(n_bins) + 1)


def _hnorm(x, w, e):
    ok = np.isfinite(x)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    a = np.histogram(x[ok], e, weights=w[ok])[0]
    v = np.histogram(x[ok], e, weights=w[ok] ** 2)[0]
    return a / a.sum(), np.sqrt(np.clip(v, 0, None)) / a.sum()


def _pull(hd, hm):
    s = np.sqrt(hd[1] ** 2 + hm[1] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, (hd[0] - hm[0]) / s, np.nan)


def _chi2_ndf(hd, hm):
    p = _pull(hd, hm)
    ok = np.isfinite(p)
    return float((p[ok] ** 2).sum() / max(ok.sum() - 1, 1))


@_styled
def _plot_validation(out_dir, groups, vd, vm, w_d, series, edges, labels, ch):
    """Dado sWeighted (pontos), MC sem correcao (cheio) e o MC com cada peso de series (linhas), 2 x 2 paineis por
    PDF (3 x 3 num grupo de 9), um grupo de variaveis por PDF (splot_validation_<CH>_<grupo>_<i>.pdf); pull do MC sem correcao e da ultima
    serie (a final). series = [(pesos, rotulo, cor, linha, marcador, nome curto)].
    -> ({variavel: [chi2/ndf de cada curva]}, caminhos)."""
    plt = _plt()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from .plotting import grid_header

    os.makedirs(out_dir, exist_ok=True)
    allser = [(None, "MC uncorrected", C_MC_EDGE, None, "s", "uncorrected")] + list(series)
    with_pull = [allser[0], allser[-1]]
    handles = ([Line2D([], [], color=C_DATA, marker="o", ls="none", ms=14, label=r"Data $\times$ sWeight"),
                Patch(fc=C_MC, ec=C_MC_EDGE, lw=2.5, label="MC uncorrected")]
               + [Line2D([], [], color=c, lw=5, ls=ls, label=lab) for _, lab, c, ls, _, _ in series]
               + [Line2D([], [], color=c, marker=mk, ls="none", ms=16, mfc="none" if i == 0 else c, mew=3,
                         label=f"Pull: {nm}") for i, (_, _, c, _, mk, nm) in enumerate(with_pull)])
    PW, PH, TOP = 17.0, 15.5, 4.4
    out, paths = {}, []
    for gname, names in groups.items():
        ncol = nrow = 3 if len(names) == 9 else 2
        per_page = ncol * nrow
        W, H = PW * ncol, PH * nrow + TOP
        pages = [names[i:i + per_page] for i in range(0, len(names), per_page)]
        for gi, page in enumerate(pages, start=1):
            fig = plt.figure(figsize=(W, H))
            outer = fig.add_gridspec(nrow, ncol, hspace=0.3, wspace=0.26, top=1 - TOP / H, bottom=1.7 / H,
                                     left=2.8 / W, right=1 - 0.5 / W)
            for k, n in enumerate(page):
                e = edges[n]
                c = 0.5 * (e[1:] + e[:-1])
                hd = _hnorm(vd[n], w_d, e)
                hs = [_hnorm(vm[n], w, e) for w, *_ in allser]
                chis = [_chi2_ndf(hd, h) for h in hs]
                out[n] = chis
                inner = outer[k // ncol, k % ncol].subgridspec(2, 1, height_ratios=[3, 1.2], hspace=0.05)
                ax = fig.add_subplot(inner[0])
                axp = fig.add_subplot(inner[1], sharex=ax)
                ax.stairs(hs[0][0], e, fill=True, color=C_MC, lw=0)
                ax.stairs(hs[0][0], e, color=C_MC_EDGE, lw=2.5)
                for h, (_, _, col, ls, _, _) in zip(hs[1:], series):
                    ax.stairs(h[0], e, color=col, lw=4.5, ls=ls)
                ax.errorbar(c, hd[0], hd[1], fmt="o", color=C_DATA, ms=9, lw=2.2, zorder=5)
                ax.set_ylim(0, 1.45 * max([hd[0].max()] + [h[0].max() for h in hs]))
                ax.set_xlim(e[0], e[-1])
                ax.tick_params(labelbottom=False)
                ax.text(0.04, 0.95, rf"$\chi^2$/ndf: {chis[0]:.1f} $\rightarrow$ {chis[-1]:.1f}",
                        transform=ax.transAxes, va="top", fontsize=FS - 6)
                for i_s, (h, (_, _, col, _, mk, _)) in enumerate(((hs[0], allser[0]), (hs[-1], allser[-1]))):
                    p = _pull(hd, h)
                    xs = c + (i_s - 0.5) * 0.2 * np.diff(e)
                    ins = np.abs(p) <= LIM_PULL
                    mfc = "none" if i_s == 0 else col
                    axp.plot(xs[ins], p[ins], mk, color=col, mfc=mfc, mew=2.5, ms=11)
                    for sgn, mk_out in ((1, "^"), (-1, "v")):
                        o = sgn * p > LIM_PULL
                        axp.plot(xs[o], np.full(int(o.sum()), sgn * LIM_PULL), mk_out, color=col, mfc=mfc, mew=2.5,
                                 ms=14)
                axp.axhline(0, color="black", lw=1.5)
                for v in (-3, 3):
                    axp.axhline(v, color=C_SPECIES["comb"], ls="--", lw=1.5)
                axp.set_ylim(-5.6, 5.6)
                axp.set_yticks([-3, 0, 3])
                axp.set_xlabel(labels[n])
                if k % ncol == 0:
                    ax.set_ylabel("Fraction / bin")
                    axp.set_ylabel("Pull")
            fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=FS - 6,
                       bbox_to_anchor=(0.5, 1 - 0.25 / H), frameon=False, columnspacing=1.5)
            grid_header(fig, ch, fontsize=FS)
            paths.append(os.path.join(out_dir, f"splot_validation_{ch}_{gname}_{gi}.pdf"))
            fig.savefig(paths[-1])
            plt.close(fig)
    return out, paths


# ---------------------------------------------------------------------------------------------------- saidas

def _write_root(path, columns):
    import uproot
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    cols = {k: np.asarray(v) for k, v in columns.items()}
    with uproot.recreate(tmp) as f:
        f.mktree(TREE, {k: v.dtype for k, v in cols.items()})
        f[TREE].extend(cols)
    os.replace(tmp, path)


def _per_file(rd, n_entries, values, out_paths, ints=()):
    """Grava values (uma linha por candidato lido) num arquivo por arquivo de entrada, linha a linha com a entrada
    (0 nas linhas fora do intervalo do fit)."""
    for i, path in enumerate(out_paths):
        mine = rd["_file"] == i
        n_i, rows = int(n_entries[i]), rd["_entry"][mine]
        inr = np.zeros(n_i, dtype=bool)
        inr[rows] = True
        cols = {"entry": np.arange(n_i, dtype=np.int64), "in_fit_range": inr}
        for k, v in values.items():
            arr = np.full(n_i, -1 if k in ints else 0, dtype=np.int64 if k in ints else float)
            arr[rows] = np.asarray(v)[mine]
            cols[k] = arr
        _write_root(path, cols)


# --------------------------------------------------------------------------------------------------------- run

def run_splot(channel, data_files, mc_files, results_dir, data_samples, mc_samples, sweights_out=None,
              mc_weights_out=None, paths_config=None, config=None, make_plots=True, log=print):
    from fits import bmass

    from . import dalitz as dz
    from . import mcreweight as mcr
    from . import runblocks

    t0 = time.time()
    cfg = config if isinstance(config, dict) else load_config(config)
    mcfg = bmass.load_config()
    dcfg = dz.load_config()
    st = bmass.channel_setup(channel, mcfg)
    ch, (lo, hi), mass = st["channel"], st["range"], st["mass_branch"]
    threads = mcr.n_jobs(datasets.n_threads(paths_config))
    data_files, mc_files = list(data_files), list(mc_files)
    for out, inp, what in ((sweights_out, data_files, "sWeights"), (mc_weights_out, mc_files, "pesos do MC")):
        if out is not None and len(out) != len(inp):
            raise ValueError(f"sPlot {ch}: um arquivo de {what} por arquivo de entrada ({len(out)} x {len(inp)})")
    os.makedirs(results_dir, exist_ok=True)
    blocks_dir = os.path.join(results_dir, "blocks")
    if make_plots:
        import glob
        import shutil
        for old in glob.glob(os.path.join(results_dir, "*.pdf")):
            os.remove(old)
        for sub in ("fits", "validation", "blocks"):
            shutil.rmtree(os.path.join(results_dir, sub), ignore_errors=True)
        os.makedirs(blocks_dir, exist_ok=True)
    nb_plot = int(mcfg.get("plot_bins", 100))

    # ---- variaveis: BDT, reweighters, validacao
    feats = mva_features(cfg)
    rw = cfg.get("reweighter") or {}
    axes_of, dz_labels, _ = dz.momentum_axes(ch, dcfg)
    dp_axes = list(axes_of["dalitz"])
    rw_vars = {"DP": list(dict.fromkeys((rw.get("dalitz") or {}).get("vars") or (["SQDP_M", "SQDP_TH"] + dp_axes))),
               "KV": list(dict.fromkeys(list((rw.get("kinematics_vertex") or {}).get("vars") or [])
                                        + (feats if (rw.get("kinematics_vertex") or {}).get("with_mva_features", True)
                                           else []))),
               "ACC": list(dict.fromkeys((rw.get("acceptance") or {}).get("vars") or []))}
    vg = cfg.get("validation_groups") or {}
    if isinstance(vg, list):
        vg = {f"group{i}": g for i, g in enumerate(vg, start=1)}
    val_groups = {gname: list(dict.fromkeys(feats if g == "mva" else (dp_axes + ["SQDP_M", "SQDP_TH"]) if g == "dalitz"
                                            else list(g))) for gname, g in vg.items()}
    val_names = list(dict.fromkeys(sum(val_groups.values(), [])))
    cv = (cfg.get("correction") or {}).get("vars") or {}
    need = list(dict.fromkeys(val_names + sum(rw_vars.values(), []) + feats
                              + [n for n in list(cv.get("train") or []) + list(cv.get("check") or [])
                                 if not str(n).startswith("@")]))
    import uproot
    keys = None
    for f in (data_files[0], mc_files[0]):
        with uproot.open(f) as rf:
            keys = set(rf[TREE].keys()) if keys is None else keys & set(rf[TREE].keys())
    missing = {n: [b for b in _raw(n) if b not in keys] for n in need}
    missing = {n: v for n, v in missing.items() if v}
    if missing:
        log(f"[SPLOT {ch}] AVISO: sem branch nas ntuplas (ficam fora): {missing}")
    need = [n for n in need if n not in missing]
    val_names = [n for n in val_names if n not in missing]
    val_groups = {g: [n for n in v if n not in missing] for g, v in val_groups.items()}
    val_groups = {g: v for g, v in val_groups.items() if v}
    rw_vars = {k: [n for n in v if n not in missing] for k, v in rw_vars.items()}
    branches = list(dict.fromkeys([mass, "RUNNUMBER", "nLongTracks"] + dz.MOMENTA + [b for n in need for b in _raw(n)]))

    dd, n_data_rows = _read(data_files, branches, mass, lo, hi, threads)
    md, n_mc_rows = _read(mc_files, branches, mass, lo, hi, threads)
    for cols in (dd, md):
        _add_derived(cols, need, ch, dcfg)
    log(f"[SPLOT {ch}] {lo:.0f}-{hi:.0f} MeV: dado {len(dd[mass])}, MC {len(md[mass])} | {time.time() - t0:.0f} s")

    # ---- blocos de run
    d_pol = np.array([runblocks.polarity(data_samples[i]) for i in dd["_file"]], dtype=object)
    runs_pol = {p: dd["RUNNUMBER"][d_pol == p] for p in set(d_pol) if p}
    blocks = runblocks.resolve(cfg.get("run_blocks"), runs_pol, list(mc_samples))
    if not blocks:
        raise RuntimeError(f"sPlot {ch}: nenhum bloco de run (dado {list(data_samples)}, MC {list(mc_samples)})")
    d_block = runblocks.assign(dd["RUNNUMBER"], d_pol, blocks)
    m_block = np.array([mc_samples[i] if mc_samples[i] in blocks else "" for i in md["_file"]], dtype=object)
    d_in, m_in = d_block != "", m_block != ""
    for b, (r0, r1) in blocks.items():
        log(f"[SPLOT {ch}] bloco {b}: runs {r0}-{r1}, dado {int((d_block == b).sum())}, MC {int((m_block == b).sum())}")
    log(f"[SPLOT {ch}] fora dos blocos: dado {int((~d_in).sum())}, MC {sorted({mc_samples[i] for i in md['_file'][~m_in]})}")

    # ---- fit e sWeights por bloco
    peaks = bmass.fit_peaks(ch, "final", paths_config, mcfg, log)
    max_edm = float(cfg.get("max_edm_accept", 0.01))
    fits, species = {}, []
    sw_all = {}
    for b in blocks:
        sel_d, sel_m = d_block == b, m_block == b
        sig = bmass.fit_signal_mc(md[mass][sel_m].astype(float), lo, hi, mcfg)
        m = dd[mass][sel_d].astype(float)
        res = bmass.fit(bmass.Model(ch, sig["values"], peaks, lo, hi, mcfg), m, mcfg, log)
        my, P = bmass.fit_yields_only(res, m)
        N = np.array([my.values[f"N_{s}"] for s in res.model.species])
        N_err = np.array([my.errors[f"N_{s}"] for s in res.model.species])
        sw, V = bmass.sweights(P, N)
        del P
        dev_sum, dev_evt = float(np.abs(sw.sum(1) / N - 1).max()), float(np.abs(sw.sum(0) - 1).max())
        problems = []
        if not res.valid:
            msg = f"fit do dado: Minuit diz invalido (edm = {res.mi.fmin.edm:.2g}, no limite: {res.at_limit})"
            if res.mi.fmin.edm < max_edm:
                log(f"[SPLOT {ch} {b}] AVISO: {msg} -- aceito, edm < max_edm_accept = {max_edm:g}")
            else:
                problems.append(msg)
        if not my.valid:
            problems.append("refit dos rendimentos (base dos sWeights) invalido")
        if dev_sum > 1e-3 or dev_evt > 1e-3:
            problems.append(f"somas dos sWeights erradas (max|sum w/N - 1| = {dev_sum:.1e}, "
                            f"max|sum_s w_s - 1| = {dev_evt:.1e})")
        if problems:
            raise RuntimeError(f"sPlot {ch} bloco {b} invalido (nada gravado): " + "; ".join(problems))
        for k, s in enumerate(res.model.species):
            sw_all.setdefault(s, np.zeros(len(dd[mass])))[sel_d] = sw[k]
            if s not in species:
                species.append(s)
        fit_sum = res.summary(nb_plot)
        fits[b] = {"sig": sig, "res": res, "N": N, "N_err": N_err, "V": V, "sw_sig": sw[0], "summary": fit_sum,
                   "checks": {"max_rel_dev_sum_w": dev_sum, "max_dev_sum_species": dev_evt}}
        log(f"[SPLOT {ch} {b}] " + ", ".join(f"N_{s} = {n:.0f} +- {e:.0f}" for s, n, e in
                                             zip(res.model.species, N, N_err))
            + f" | chi2/ndf = {fit_sum['chi2_ndf']:.2f} | no limite: {res.at_limit}")
    w_d = sw_all["sig"][d_in]

    # ---- correcao do MC (receita: w_PID = w_nLT, sem PIDCalib -> GBReweighter; utils_selections/mccorr.py)
    from . import mccorr
    c = mccorr.settings(cfg)
    n_sig = {b: float(F["N"][0]) for b, F in fits.items()}
    n_sig_tot = sum(n_sig.values())
    blist = list(fits)
    bm, bd = m_block[m_in], d_block[d_in]
    _tv = (c.get("vars") or {}).get("train") or (["nLongTracks"] + rw_vars["KV"] + ["@dalitz"])
    tokens = {"@dalitz": dp_axes + ["SQDP_M", "SQDP_TH"], "@mva": feats}
    train_vars = list(dict.fromkeys(x for t in _tv for x in tokens.get(t, [t])))
    lost = [n for n in train_vars if n not in md or n not in dd]
    if lost:
        raise RuntimeError(f"sPlot {ch}: variaveis de treino do reweighter sem coluna: {lost}")
    check_vars = [n for n in dict.fromkeys((c.get("vars") or {}).get("check") or [])
                  if n not in train_vars and n in md and n in dd]
    _check_no_pid({"treino do reweighter": train_vars, "features do MVA": feats})
    neg = mcr.negative_weight_treatment()
    log(f"[SPLOT {ch}] treino do GBReweighter ({len(train_vars)}): {', '.join(train_vars)}")

    def X(cols, names, sel):
        return mcr.matrix({n: cols[n][sel] for n in names}, names)
    Xm, Xd = X(md, train_vars, m_in), X(dd, train_vars, d_in)
    check = (X(md, check_vars, m_in), X(dd, check_vars, d_in)) if check_vars else None
    if check_vars:
        log(f"[SPLOT {ch}] so no chi2 do Optuna ({len(check_vars)}): {', '.join(check_vars)}")

    # w_PID = w_nLT: razao dado(sWeights) / MC do nLongTracks em quantis do dado, por bloco
    nlt_bins = int((cfg.get("nlt") or {}).get("n_bins", 15))
    w_nlt0, nlt_hist = np.ones(len(bm)), {}
    for b in blist:
        sm, sd = bm == b, bd == b
        w_b, e_, r_ = mcr.nlt_weights(dd["nLongTracks"][d_in][sd], w_d[sd], md["nLongTracks"][m_in][sm], nlt_bins)
        w_nlt0[sm], nlt_hist[b] = w_b, (e_, r_)
    w_nlt = mccorr.block_scale(w_nlt0, bm, n_sig)
    w_unc = mccorr.block_scale(np.ones(len(bm)), bm, n_sig)

    # 30% de TESTE por bloco: o Optuna nunca ve; o fechamento final e medido nele
    rng = np.random.default_rng(int(c["seed"]))
    is_te_m, is_te_d = rng.random(len(bm)) < c["test_fraction"], rng.random(len(bd)) < c["test_fraction"]
    tr_m, te_m = np.flatnonzero(~is_te_m), np.flatnonzero(is_te_m)
    tr_d, te_d = np.flatnonzero(~is_te_d), np.flatnonzero(is_te_d)

    cfg_path = config if isinstance(config, str) else (DEFAULT_CONFIG if config is None else None)
    o = c["optuna"]
    stored = (cfg.get("optuna_best") or {}).get(ch)
    if stored and stored.get("vars") != train_vars:
        stored = None   # hiperparametros de outra lista de variaveis: roda o Optuna de novo
    opt = None
    if o["mode"] == "always" or (o["mode"] == "auto" and not stored):
        opt = mccorr.optimize(ch, Xm, Xd, w_d, bm, bd, blist, n_sig, tr_m, tr_d, c,
                              os.path.join(results_dir, "optuna"), threads, log, wm=w_nlt0, check=check)
        opt["vars"] = train_vars
        best, source = opt["best"]["params"], f"optuna ({opt['n_trials']} trials, {opt['study']})"
        if cfg_path and o["mode"] != "always":
            mccorr.save_best(ch, opt, cfg_path, log)
    elif stored:
        best, source = stored["params"], f"splot.yaml optuna_best ({stored.get('date')})"
    else:
        best, source = c["params"], "splot.yaml correction.params (sem Optuna)"
    log(f"[SPLOT {ch}] hiperparametros: {best} | fonte: {source}")

    # producao: 2 folds em TODOS os eventos (cada candidato recebe o peso do modelo que nao o viu)
    prod = mccorr.kfold_blocks(best, Xm, Xd, w_d, bm, bd, blist, np.arange(len(bm)), np.arange(len(bd)),
                               n_folds=c["n_folds"], n_max=c["n_max"], w_max=c["w_max"], seed=int(c["seed"]) + 1,
                               threads=threads, wm=w_nlt0)
    w_final = mccorr.block_scale(w_nlt0 * prod["w"], bm, n_sig)
    log(f"[SPLOT {ch}] N efetivo do MC ({len(bm)}): sem correcao {mcr.n_eff(w_unc):.0f}, w_nLT {mcr.n_eff(w_nlt):.0f}, "
        f"w_mc {mcr.n_eff(w_final):.0f} | no teto w_max={c['w_max']:g}: {prod['at_cap'].mean():.2%}")

    # fechamento no TESTE: classificador fixo nas variaveis de treino, AUC com os sWeights com sinal
    cl = c["closure"]
    test = {}
    for k, w in (("uncorrected", w_unc), ("w_nlt", w_nlt), ("new", w_final)):
        test[k] = mcr.closure(Xm[te_m], w[te_m], Xd[te_d], w_d[te_d], cl["classifier"], n_folds=cl["n_folds"],
                              seed=int(c["seed"]), n_max=cl["n_max"], n_boot=cl["n_bootstrap"], groups_m=bm[te_m],
                              groups_d=bd[te_d], names=train_vars, importance=(k == "new"))
        log(f"[SPLOT {ch}] fechamento no TESTE, {k}: AUC = {test[k]['auc']:.4f} +- {test[k]['auc_err'] or 0:.4f} | "
            + ", ".join(f"{b} {g['auc']:.3f}" for b, g in test[k]["groups"].items()))
    closure = {"vars": train_vars,
               "test": {k: {"auc": r["auc"], "auc_err": r["auc_err"], "auc_clipped_sweights": r["auc_clipped"],
                            "per_block": r["groups"], "importance": r.get("importance")} for k, r in test.items()}}

    # ---- chi2 dado x MC por variavel e etapa (treino + so verificacao)
    comp = {c_[0]: (c_[1], c_[2]) for c_ in cfg.get("compare") or []}
    trk = {f"@{i}": "$" + chreg.LATEX_SPECIES[s] + f"_{i}$" for i, s in enumerate(chreg.get(ch).species, start=1)}

    def label_of(n):
        lab = dz_labels.get(n) or (comp.get(n) or (n, None))[0]
        for k, v in trk.items():
            lab = lab.replace(k, v)
        return lab
    tab_names = list(dict.fromkeys(val_names + train_vars))
    vd = {n: _tr(dd[n][d_in], (comp.get(n) or (None, None))[1]) for n in tab_names}
    vm = {n: _tr(md[n][m_in], (comp.get(n) or (None, None))[1]) for n in tab_names}
    nbv = int(cfg.get("n_bins_compare", 40))
    edges = {n: _edges(vd[n], vm[n], (cfg.get("plot_range") or {}).get(n), nbv) for n in tab_names}
    stages = {"uncorrected": w_unc, "w_nlt": w_nlt, "w_mc": w_final}
    chi2_tab = {n: {s: _chi2_ndf(_hnorm(vd[n], w_d, edges[n]), _hnorm(vm[n], w, edges[n])) for s, w in stages.items()}
                for n in tab_names}

    # ---- gravacao (w_acc = w_nLT: sem correcao de aceitancia por enquanto)
    written = {"sweights": [], "mc_weights": []}
    if sweights_out:
        idx = {b: i for i, b in enumerate(blocks)}
        vals = {f"sw_{s}": sw_all[s] for s in species}
        vals["block"] = np.array([idx.get(b, -1) for b in d_block], dtype=np.int64)
        _per_file(dd, n_data_rows, vals, sweights_out, ints=("block",))
        written["sweights"] = list(sweights_out)
    if mc_weights_out:
        def full(x):
            out = np.zeros(len(md[mass]))
            out[m_in] = x
            return out
        _per_file(md, n_mc_rows, {"w_mc": full(w_final), "w_acc": full(w_nlt), "w_nlt": full(w_nlt)}, mc_weights_out)
        written["mc_weights"] = list(mc_weights_out)

    # ---- plots
    plots, chi2_sdp = {}, {}
    if make_plots:
        p = lambda name: os.path.join(results_dir, name)
        pb = lambda name: os.path.join(blocks_dir, name)
        plots["runs"] = _plot_runs(p(f"splot_runs_{ch}.pdf"), dd["RUNNUMBER"], d_block, blocks, ch)
        for pk in peaks:
            plots[pk["name"]] = bmass.plot_peak(p(f"splot_peak_{pk['src']}_to_{ch}.pdf"), pk, ch)
        for b, F in fits.items():
            sel_m = m_block == b
            plots[f"signal_mc_{b}"] = bmass.plot_signal_mc(pb(f"splot_signal_mc_{ch}_{b}.pdf"),
                                                           md[mass][sel_m].astype(float), F["sig"], ch, nb_plot)
            for log_y in (False, True):
                sfx = "_log" if log_y else ""
                plots[f"mass_fit_{b}{sfx}"] = bmass.plot_result(
                    pb(f"splot_mass_fit_{ch}_{b}{sfx}.pdf"), F["res"], n_bins=nb_plot, log=log_y,
                    box_lines={"all": [runblocks.label(b, blocks)]})
            plots[f"sweights_{b}"] = _plot_weights(pb(f"splot_sweights_{ch}_{b}.pdf"), F["res"], F["N"], F["V"],
                                                   F["sw_sig"], ch)
        plots["sweights"] = _plot_sweights_species(p(f"splot_sweights_{ch}.pdf"), fits, blocks, ch)
        plots["w_nlt"] = _plot_nlt(p(f"splot_w_nLT_{ch}.pdf"), nlt_hist, ch)
        sq = ["SQDP_M", "SQDP_TH"]
        plots["sdp"], chi2_sdp = _plot_sdp(p(f"splot_SDP_reweighter_{ch}.pdf"),
                                           np.column_stack([md[n][m_in] for n in sq]),
                                           np.column_stack([dd[n][d_in] for n in sq]), w_d, w_nlt, w_final, ch, dcfg)
        plots["closure_roc"] = _plot_roc(p(f"splot_closure_ROC_{ch}.pdf"), test, blocks, ch)
        plots["weights"] = _plot_weight_dist(p(f"splot_weights_{ch}.pdf"), w_nlt, w_final, ch)
        if opt:
            plots["optuna"] = _plot_optuna(p(f"splot_optuna_{ch}.pdf"), opt, ch)
        series = [(w_nlt, r"MC $\times\, w_{nLT}$", C_VK, "--", None, "nLT"),
                  (w_final, r"MC $\times\, w_{final}$", C_CORR, "-", "o", "final")]
        _, plots["validation"] = _plot_validation(p("validation"), val_groups, vd, vm, w_d, series, edges,
                                                  {n: label_of(n) for n in val_names}, ch)

    nlt_chi2 = chi2_tab.get("nLongTracks") or {}
    table = {"auc_test_uncorrected": [test["uncorrected"]["auc"], test["uncorrected"]["auc_err"]],
             "auc_test_nlt": [test["w_nlt"]["auc"], test["w_nlt"]["auc_err"]],
             "auc_test_new": [test["new"]["auc"], test["new"]["auc_err"]],
             "nLongTracks_chi2_ndf": [nlt_chi2.get("uncorrected"), nlt_chi2.get("w_nlt"), nlt_chi2.get("w_mc")],
             "n_eff_w_mc": [mcr.n_eff(w_final), len(w_final)], "goal_auc_le_0.53": bool(test["new"]["auc"] <= 0.53)}
    summary = {
        "channel": ch, "created": datetime.datetime.now().isoformat(timespec="seconds"), "status": "ok",
        "fit_range_mev": [lo, hi], "run_blocks": {b: list(v) for b, v in blocks.items()},
        "inputs": {"data": data_files, "mc": mc_files, "peaks": {pk["src"]: pk["file"] for pk in peaks}},
        "outputs": written | {"plots": plots},
        "candidates": {"data_fit": int(len(dd[mass])), "data_in_blocks": int(d_in.sum()), "mc_fit": int(len(md[mass])),
                       "mc_in_blocks": int(m_in.sum()), "mc_test": int(len(te_m)), "data_test": int(len(te_d))},
        "peaks": [{"source": pk["src"], "file": pk["file"], "n": int(pk["m"].size), "values": pk["values"],
                   "valid": pk["fit"]["valid"]} for pk in peaks],
        "blocks": {b: {"signal_mc": F["sig"], "data_fit": F["summary"], "species": F["res"].model.species,
                       "yields": dict(zip(F["res"].model.species, F["N"])),
                       "errors": dict(zip(F["res"].model.species, F["N_err"])), "sweights_checks": F["checks"],
                       "sw_sig": {"negative_fraction": float((F["sw_sig"] < 0).mean()), "sum": float(F["sw_sig"].sum()),
                                  "n_eff": n_eff(F["sw_sig"])}}
                   for b, F in fits.items()},
        "n_sig": n_sig, "table": table,
        "correction": {"method": "w_PID = w_nLT (histograma, quantis) x GBReweighter por bloco, alvo = dado sWeighted",
                       "train_vars": train_vars, "optuna_chi2_only_vars": check_vars, "params": best,
                       "params_source": source,
                       "optuna": ({k: v for k, v in opt.items() if k != "trials"} | {"n_trials_done": len(opt["trials"])})
                       if opt else None,
                       "n_folds": c["n_folds"], "w_max": c["w_max"], "test_fraction": c["test_fraction"],
                       "negative_sweights": neg, "closure_classifier": cl["classifier"],
                       "weights": mccorr.summary_weights(w_final, prod["at_cap"], prod["at_log"], bm, blist),
                       "w_acc": "= w_nLT (sem correcao de aceitancia por enquanto)",
                       "pid": "nenhuma variavel de PID no treino nem no MVA (conferido); PIDCalib pendente"},
        "closure": closure, "chi2_sdp": chi2_sdp, "chi2_ndf_data_vs_mc": chi2_tab,
        "n_eff": {k: n_eff(w) for k, w in stages.items()},
        "time_s": time.time() - t0,
    }
    bmass.write_yaml(os.path.join(results_dir, f"splot_summary_{ch}.yaml"), summary)
    log(f"[SPLOT {ch}] AUC de fechamento no TESTE: sem correcao {table['auc_test_uncorrected'][0]:.3f} -> w_nLT "
        f"{table['auc_test_nlt'][0]:.3f} -> w_mc {table['auc_test_new'][0]:.3f} (meta <= 0.53: "
        f"{'ok' if table['goal_auc_le_0.53'] else 'NAO'}) | nLongTracks chi2/ndf "
        + " -> ".join("-" if v is None else f"{v:.1f}" for v in table["nLongTracks_chi2_ndf"])
        + f" | N_eff(w_mc) {table['n_eff_w_mc'][0]:.0f} / {table['n_eff_w_mc'][1]}")
    log(f"[SPLOT {ch}] N_sig = {n_sig_tot:.0f} em {len(blocks)} blocos | {time.time() - t0:.0f} s | {results_dir}")
    return summary


def run_channel(channel, paths_config=None, config_path=None, make_plots=True):
    """sPlot no nivel pre-MVA do pipeline: entradas e saidas nos caminhos de utils_selections/datasets."""
    ch = chreg.get(channel).name
    level = datasets.premva_level(ch)
    data_samples = list(datasets.input_samples(ch, "data", paths_config))
    mc_samples = list(datasets.input_samples(ch, "mc", paths_config))
    data_files = datasets.dataset_files(ch, level, "data", paths_config=paths_config)
    mc_files = datasets.dataset_files(ch, level, "mc", paths_config=paths_config)
    sw_out = [datasets.splot_weights_path(ch, paths_config, s) for s in data_samples]
    mcw_out = [datasets.splot_weights_path(ch, paths_config, s, "mc_weights") for s in mc_samples]
    results_dir = os.path.join(datasets.results_root(paths_config), f"RESULTS_{ch}", "SPLOT")
    return run_splot(ch, data_files, mc_files, results_dir, data_samples, mc_samples, sweights_out=sw_out,
                     mc_weights_out=mcw_out, paths_config=paths_config, config=config_path, make_plots=make_plots)
