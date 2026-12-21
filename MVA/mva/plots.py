"""Plots do MVA: estilo dos plots do PID tight (LHCb2, FIT_COLOR, letras grandes, figura 14 x 10) e a legenda posta
onde cobre menos as curvas (mva/plotkit.py).

  treino     ROC, OVERTRAINING, LEARNING_LOGLOSS / LEARNING_AUC, IMPORTANCE, CORRELATION, FEATURES,
             SHAP_SUMMARY (beeswarm) e SHAP_IMPORTANCE (media de |SHAP| no sinal e na sideband)
  apply      MVA_OUTPUT
  threshold  FOM_PURITY, EFFICIENCY
"""

import os
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator

from mva import plotkit

SIG_C, BKG_C = "#1f4fd8", "#d62728"    # sinal sempre azul, sideband sempre vermelho
TEST_C, TRAIN_C = "#000000", "#ff8c00"  # teste / treino (ROC, curvas de aprendizado)
EXTRA_C = "#7d3c98"
SIG_SHADES = ["#9ec5ff", "#5b8def", "#1f4fd8", "#0b1d51"]
BKG_SHADES = ["#ffb3b3", "#f06060", "#d62728", "#7a0b0b"]
SIG_NAME, BKG_NAME = "Signal", "Sideband"
FILL_ALPHA = 0.25


# ---------------------------------------------------------------------------------------------------- estilo

def _header(*args, **kw):
    """'LHCb unofficial' acima do quadro e o decaimento a direita (utils_selections/plotting.header)."""
    from utils_selections.plotting import header
    return header(*args, **kw)


def style():
    """Estilo LHCb dos plots do MVA."""
    from utils_selections.common import get_channel_decay_latex
    from utils_selections.plotting import FIT_COLOR, FIT_FONTSIZE, apply_lhcb_style, apply_padded_xlim

    font = {"title": FIT_FONTSIZE["title"] + 8, "label": FIT_FONTSIZE["label"] + 8, "tick": FIT_FONTSIZE["tick"] + 8,
            "legend": FIT_FONTSIZE["legend"] + 4, "text": FIT_FONTSIZE["text"] + 4}

    def style_axes(ax, title=None, xlabel="", ylabel=None, legend_loc="best"):
        if title is not None:
            _header(ax, fontsize=font["title"])
            ax.text(1.0, 1.01, title, transform=ax.transAxes, ha="right", va="bottom", fontsize=font["title"] - 2)
        ax.set_xlabel(xlabel, fontsize=font["label"])
        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize=font["label"])
        ax.tick_params(axis="both", which="major", labelsize=font["tick"])
        if legend_loc:
            ax.legend(fontsize=font["legend"], loc=legend_loc, frameon=True, framealpha=0.9)

    def text_box(ax, text, x=0.035, y=0.95, va="top", ha="left"):
        ax.text(x, y, text, transform=ax.transAxes, fontsize=font["text"], verticalalignment=va,
                horizontalalignment=ha, linespacing=1.5,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.92, edgecolor="black", linewidth=1.0))

    apply_lhcb_style()
    return SimpleNamespace(apply=apply_lhcb_style, padded_xlim=apply_padded_xlim, color=FIT_COLOR, font=font,
                           figsize=(14, 10), style_axes=style_axes, text_box=text_box, decay=get_channel_decay_latex)


def _save(fig, path, tight=True):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path}")
    return path


def _hist_handle(color, filled):
    """Entrada de legenda de histograma: caixa com a borda na cor da linha."""
    return Patch(facecolor=to_rgba(color, FILL_ALPHA) if filled else "none", edgecolor=color, lw=3.6)


def _log_headroom(ax, arrays, frac=0.4):
    """y em log com folga no topo pra caixa de texto / legenda."""
    v = np.concatenate([np.ravel(a) for a in arrays]).astype(float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return
    lo, hi = np.log10(v.min()), np.log10(v.max())
    ax.set_ylim(10 ** (lo - 0.05 * (hi - lo)), 10 ** (hi + frac * (hi - lo)))


def _w(frame):
    return frame["weight"].to_numpy(dtype=float) if "weight" in frame.columns else None


def _ks_weighted(a, wa, b, wb):
    """Estatistica D do KS entre duas amostras ponderadas."""
    x = np.concatenate([a, b])
    order = np.argsort(x)
    ca = np.cumsum(np.concatenate([wa, np.zeros(len(b))])[order]) / wa.sum()
    cb = np.cumsum(np.concatenate([np.zeros(len(a)), wb])[order]) / wb.sum()
    return float(np.max(np.abs(ca - cb)))


def _ks_pvalue(d, wa, wb):
    """p-valor do KS de duas amostras para o D medido, com os tamanhos efetivos (sum w)^2 / sum w^2 das amostras."""
    from scipy.stats import kstwo
    na, nb = wa.sum() ** 2 / (wa ** 2).sum(), wb.sum() ** 2 / (wb ** 2).sum()
    return float(kstwo.sf(d, max(int(round(na * nb / (na + nb))), 1)))


def _fmt_p(p):
    """p-valor legivel: 0.123, ou 3.2 x 10^-5 (mathtext)."""
    if p >= 1e-3:
        return f"{p:.3f}"
    if p <= 0:
        return r"$< 10^{-300}$"
    e = int(np.floor(np.log10(p)))
    return rf"${p / 10 ** e:.1f} \times 10^{{{e}}}$"


def feature_label(name, cfg):
    return (cfg["feature_cfg"].get(name) or {}).get("label") or name


# ----------------------------------------------------------------------------------------------------- treino

def roc(st, ch, df, ot, out):
    fig, ax = plt.subplots(figsize=st.figsize)
    test = df[df["score_test"].notna()]
    train = ot[ot["set"] == "train"]
    from sklearn.metrics import roc_auc_score, roc_curve
    w_te, w_tr = _w(test), _w(train)
    fpr, tpr, _ = roc_curve(test["label"], test["score_test"], sample_weight=w_te)
    fpr_tr, tpr_tr, _ = roc_curve(train["label"], train["score"], sample_weight=w_tr)
    auc_te = roc_auc_score(test["label"], test["score_test"], sample_weight=w_te)
    auc_tr = roc_auc_score(train["label"], train["score"], sample_weight=w_tr)
    ax.plot(fpr, tpr, color=TEST_C, lw=4.2, label=f"Test (AUC = {auc_te:.4f})")
    ax.plot(fpr_tr, tpr_tr, color=TRAIN_C, lw=3.0, ls="--", label=f"Train (AUC = {auc_tr:.4f})")
    ax.plot([0, 1], [0, 1], color="black", lw=2.0, ls=":")
    st.style_axes(ax, title=st.decay(ch), xlabel="Background efficiency", ylabel="Signal efficiency",
                  legend_loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _save(fig, os.path.join(out, f"ROC_{ch}.pdf"))
    return {"auc_test": float(auc_te), "auc_train": float(auc_tr)}


def overtraining(st, ch, ot, out, n_bins=40):
    """Treino = histograma cheio, teste = pontos (sinal azul, sideband vermelho), y em log. Na legenda, para cada
    amostra, o teste de Kolmogorov-Smirnov treino x teste: a maior distancia entre as duas distribuicoes acumuladas
    (0 = mesma forma = sem overtraining). O p-valor (tamanhos efetivos das amostras) vai so para o model_meta.yaml."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers, widths = 0.5 * (edges[1:] + edges[:-1]), np.diff(edges)
    fig, ax = plt.subplots(figsize=(16, 12))
    ks, handles, labels, drawn = {}, [], [], []
    for lab, name, c in ((1, SIG_NAME, SIG_C), (0, BKG_NAME, BKG_C)):
        sel_tr, sel_te = (ot["label"] == lab) & (ot["set"] == "train"), (ot["label"] == lab) & (ot["set"] == "test")
        tr, te = ot.loc[sel_tr, "score"].to_numpy(), ot.loc[sel_te, "score"].to_numpy()
        wtr, wte = _w(ot.loc[sel_tr]), _w(ot.loc[sel_te])
        wtr = np.ones(len(tr)) if wtr is None else wtr
        wte = np.ones(len(te)) if wte is None else wte
        n_tr, _ = np.histogram(tr, bins=edges, weights=wtr)
        h = n_tr / (max(wtr.sum(), 1e-12) * widths)
        ax.stairs(h, edges, fill=True, color=c, alpha=FILL_ALPHA, lw=0)
        ax.stairs(h, edges, color=c, lw=3.5)
        n_te, _ = np.histogram(te, bins=edges, weights=wte)
        v_te, _ = np.histogram(te, bins=edges, weights=wte ** 2)
        norm_te = max(wte.sum(), 1e-12) * widths
        pts = ax.errorbar(centers, n_te / norm_te, yerr=np.sqrt(v_te) / norm_te, fmt="o", color=c, mec="black",
                          mew=0.8, markersize=9, elinewidth=2.0, capsize=0)
        d = _ks_weighted(tr, wtr, te, wte)
        ks[name.lower()] = {"statistic": d, "p_value": _ks_pvalue(d, wtr, wte)}
        handles += [_hist_handle(c, True), pts]
        labels += [f"{name} train", f"{name} test (KS test: {d:.3f})"]
        drawn += [h, n_te / norm_te]
    ax.set_yscale("log")
    _log_headroom(ax, drawn, frac=0.6)
    st.style_axes(ax, title=st.decay(ch), xlabel="BDT probability", ylabel="Normalised density", legend_loc=None)
    ax.set_xlim(0, 1)
    ax.legend(handles, labels, fontsize=st.font["legend"], loc="upper center", ncol=2, frameon=False,
              columnspacing=1.2, handletextpad=0.5)
    _save(fig, os.path.join(out, f"OVERTRAINING_{ch}.pdf"))
    return ks


def learning(st, ch, evals, metric, out, test_name="Test", early=False):
    """Treino e teste, MEDIA dos modelos do k-fold, com todas as arvores treinadas (no uGB os pesos tem as duas classes
    de mesma soma, entao treino e teste sao comparaveis). Com early stopping: a linha pontilhada e o numero de arvores
    escolhido (media dos folds) e a faixa azul clara vai do menor ao maior fold. Folds treinados com mais arvores
    (sem plato no primeiro treino) entram na media so ate onde tem curva."""
    n = max(len(e["validation_0"][metric]) for e in evals)

    def avg(key):
        a = np.full((len(evals), n), np.nan)
        for i, e in enumerate(evals):
            a[i, :len(e[key][metric])] = e[key][metric]
        return np.nanmean(a, axis=0)
    tr, te = avg("validation_0"), avg("validation_1")
    it = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=st.figsize)
    l_tr, = ax.plot(it, tr, color=TRAIN_C, lw=3.2, ls="--")
    l_te, = ax.plot(it, te, color=TEST_C, lw=4.2)
    st.style_axes(ax, title=st.decay(ch), xlabel="Number of trees", ylabel="Log loss" if metric == "logloss" else "AUC",
                  legend_loc=None)
    ax.set_xlim(0, n)
    handles, labels, curves = [l_tr, l_te], ["Train", test_name], [(ax, it, tr), (ax, it, te)]
    best = [int(e["best_iteration"]) for e in evals if e.get("best_iteration")]
    if early and best:
        nb = float(np.mean(best))
        if min(best) != max(best):
            ax.axvspan(min(best), max(best), color="#9ec5ff", alpha=0.3, lw=0, zorder=0)
        handles.append(ax.axvline(nb, color="black", ls=":", lw=3.0, zorder=5))
        labels.append(f"Early stopping: {nb:.0f} trees")
        curves.append((ax, [nb, nb], ax.get_ylim()))
    fig.tight_layout()
    plotkit.place_legend(fig, ax, handles, labels, curves, fontsize=st.font["legend"] + 8, frameon=True,
                         framealpha=0.9)
    _save(fig, os.path.join(out, f"LEARNING_{metric.upper()}_{ch}.pdf"), tight=False)


def importance(st, ch, gains_per_fold, feats, cfg, out):
    gains = []
    for g in gains_per_fold:
        g = np.asarray(g, float)
        gains.append(g / g.sum() if g.sum() > 0 else g)
    gains = np.array(gains)
    mean, std = gains.mean(axis=0), gains.std(axis=0)
    order = np.argsort(mean)
    fig, ax = plt.subplots(figsize=(22, 1.1 * len(feats) + 4))
    ax.barh(np.arange(len(feats)), mean[order], xerr=std[order] if len(gains) > 1 else None,
            color=EXTRA_C, alpha=0.85, ecolor="black", capsize=6)
    ax.set_xlim(0, 1.15 * float((mean + std).max()))
    ax.set_yticks(np.arange(len(feats)))
    ax.set_yticklabels([feature_label(feats[i], cfg) for i in order])
    st.style_axes(ax, title=st.decay(ch), xlabel="Relative importance (gain)", legend_loc=None)
    ax.tick_params(axis="y", labelsize=st.font["tick"] - 4)
    _save(fig, os.path.join(out, f"IMPORTANCE_{ch}.pdf"))
    return {feats[i]: float(mean[i]) for i in order[::-1]}


SHAP_XLABEL = "SHAP value (impact on the BDT response)"


def _beeswarm_offsets(v, rng, n_bins=100):
    """Deslocamento vertical do beeswarm (como no pacote shap): os pontos de um mesmo bin de SHAP se empilham,
    alternando em cima e embaixo; normalizado em [-1, 1]."""
    span = v.max() - v.min()
    q = np.round(n_bins * (v - v.min()) / (span if span > 0 else 1.0))
    ys = np.zeros(len(v))
    layer, last = 0, None
    for i in np.argsort(q + rng.normal(0.0, 1e-6, len(v))):
        if q[i] != last:
            layer, last = 0, q[i]
        ys[i] = np.ceil(layer / 2) * (1 if layer % 2 else -1)
        layer += 1
    top = np.abs(ys).max()
    return ys / top if top > 0 else ys


def shap_summary(st, ch, sh, feats, cfg, out):
    """Beeswarm do SHAP: uma linha por variavel (a mais importante em cima), cada ponto um candidato (sinal e sideband
    do teste), x = SHAP, cor = valor da variavel (posicao no ranking da amostra: baixo = azul, alto = vermelho)."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from scipy.stats import rankdata
    phi, X = sh["phi"], sh["X"]
    order = np.argsort(np.abs(phi).mean(axis=0))
    cmap = plt.get_cmap("coolwarm")
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(st.figsize[0] + 2, max(st.figsize[1], 1.15 * len(feats) + 2.5)))
    for row, j in enumerate(order):
        x = X[:, j]
        ok = np.isfinite(x)
        color = np.full(len(x), 0.5)
        if ok.sum() > 1:
            color[ok] = (rankdata(x[ok]) - 1) / (ok.sum() - 1)
        ax.scatter(phi[:, j], row + 0.38 * _beeswarm_offsets(phi[:, j], rng), c=color, cmap=cmap, vmin=0, vmax=1,
                   s=16, lw=0, alpha=0.85, rasterized=True, zorder=3)
    ax.axvline(0.0, color="black", lw=1.8, zorder=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([feature_label(feats[j], cfg) for j in order])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(-0.7, len(order) - 0.3)
    st.style_axes(ax, title=st.decay(ch), xlabel=SHAP_XLABEL, legend_loc=None)
    ax.tick_params(axis="y", which="both", length=0, labelsize=st.font["tick"] - 4)
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), ax=ax, pad=0.02, aspect=35)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=st.font["tick"] - 4, length=0)
    cb.set_label("Feature value", fontsize=st.font["label"] - 4)
    cb.outline.set_visible(False)
    _save(fig, os.path.join(out, f"SHAP_SUMMARY_{ch}.pdf"))


def shap_importance(st, ch, sh, feats, cfg, out):
    """Media de |SHAP| por variavel, no sinal (MC) e na sideband, ordenada pela media das duas amostras juntas."""
    phi, y = np.abs(sh["phi"]), sh["y"]
    tot = phi.mean(axis=0)
    order = np.argsort(tot)
    pos, h = np.arange(len(feats)), 0.38
    fig, ax = plt.subplots(figsize=(22, 1.1 * len(feats) + 4))
    b_s = ax.barh(pos + h / 2, phi[y == 1].mean(axis=0)[order], height=h, color=SIG_C, alpha=0.85)
    b_b = ax.barh(pos - h / 2, phi[y == 0].mean(axis=0)[order], height=h, color=BKG_C, alpha=0.85)
    ax.set_yticks(pos)
    ax.set_yticklabels([feature_label(feats[j], cfg) for j in order])
    ax.yaxis.set_minor_locator(NullLocator())
    st.style_axes(ax, title=st.decay(ch), xlabel=r"mean $|$SHAP value$|$", legend_loc=None)
    ax.tick_params(axis="y", which="both", length=0, labelsize=st.font["tick"] - 4)
    ax.set_xlim(0, 1.15 * max(float(phi[y == 1].mean(axis=0).max()), float(phi[y == 0].mean(axis=0).max())))
    ax.legend([b_s, b_b], [f"{SIG_NAME} (MC)", f"{BKG_NAME} (data)"], fontsize=st.font["legend"], loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True)
    _save(fig, os.path.join(out, f"SHAP_IMPORTANCE_{ch}.pdf"))
    return {feats[j]: float(tot[j]) for j in order[::-1]}


def correlation(st, ch, df, feats, cfg, out):
    """Matriz de correlacao, sinal (MC, com o peso do treino) e sideband lado a lado, escala de cor comum."""
    from mpl_toolkits.axes_grid1 import ImageGrid
    labels = [feature_label(f, cfg) for f in feats]
    n = len(feats)
    fig = plt.figure(figsize=(30, 13))
    grid = ImageGrid(fig, 111, nrows_ncols=(1, 2), axes_pad=0.5, share_all=True, label_mode="L",
                     cbar_location="right", cbar_mode="single", cbar_size="4%", cbar_pad=0.4)
    for ax, (lab, name) in zip(grid, ((1, "Signal (MC)"), (0, "Sideband (data)"))):
        sub = df.loc[df["label"] == lab]
        cov = np.cov(sub[feats].to_numpy(dtype=float).T, aweights=_w(sub))
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        for i in range(n):
            for j in range(n):
                txt = f"{corr[i, j]:.2f}"
                ax.text(j, i, "0.00" if txt == "-0.00" else txt, ha="center", va="center",
                        fontsize=st.font["text"] - 6, color="white" if abs(corr[i, j]) >= 0.7 else "black")
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=60, ha="right", rotation_mode="anchor", fontsize=st.font["tick"] - 8)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=st.font["tick"] - 8)
        ax.tick_params(which="both", length=0, top=False, right=False)
        ax.minorticks_off()
        _header(ax, data=lab == 0, fontsize=st.font["title"] - 4)
        ax.text(1.0, 1.01, f"{st.decay(ch)}, {name}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=st.font["title"] - 8)
    cb = grid.cbar_axes[0].colorbar(im)
    cb.set_label("Correlation coefficient", fontsize=st.font["label"] - 6)
    cb.ax.tick_params(labelsize=st.font["tick"] - 8)
    _save(fig, os.path.join(out, f"CORRELATION_{ch}.pdf"), tight=False)


def _wcorr(x, y, w):
    w = np.ones(len(x)) if w is None else w
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    sx, sy = np.average((x - mx) ** 2, weights=w), np.average((y - my) ** 2, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(sx * sy)) if sx > 0 and sy > 0 else 0.0


def mass_correlation(st, ch, df, feats, cfg, out, mass, n_slices=4):
    """Correlacao de cada variavel com a massa do B, DENTRO de cada amostra do treino (sinal = MC no intervalo do fit,
    com o peso do treino; fundo = sideband do dado, m > background.min_mev):
      pagina 1   coeficiente de correlacao rho(variavel, m) no sinal e na sideband
      depois     uma pagina por variavel: a forma de m(B) em fatias (quartis) da variavel, sinal a esquerda (tons de
                 azul) e sideband a direita (tons de vermelho). Formas iguais = a variavel nao esculpe a massa (um
                 corte nela nao muda a resolucao do sinal nem a inclinacao do combinatorio)."""
    from matplotlib.backends.backend_pdf import PdfPages
    from utils_selections.plotting import FS, header

    labels = [feature_label(f, cfg) for f in feats]
    sets = [(1, SIG_C, SIG_SHADES, "signal (MC)"), (0, BKG_C, BKG_SHADES, "sideband (data)")]
    path = os.path.join(out, f"MASS_CORRELATION_{ch}.pdf")
    os.makedirs(out, exist_ok=True)
    rho = {}
    with PdfPages(path) as pdf:
        fig, ax = plt.subplots(figsize=(30, 16))
        x = np.arange(len(feats))
        for k, (lab, color, _, name) in enumerate(sets):
            sub = df.loc[df["label"] == lab]
            rho[lab] = [_wcorr(sub[f].to_numpy(float), sub[mass].to_numpy(float), _w(sub)) for f in feats]
            ax.bar(x + (k - 0.5) * 0.4, rho[lab], 0.4, color=color, edgecolor="black", lw=1.5, label=name)
        ax.axhline(0.0, color="black", lw=2)
        top = max(0.1, 1.5 * max(abs(v) for r in rho.values() for v in r))
        ax.set_ylim(-top, top)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=50, ha="right", rotation_mode="anchor", fontsize=FS - 12)
        ax.set_ylabel(r"correlation with $m(B)$ inside each sample")
        ax.legend(loc="upper right", fontsize=FS - 6)
        header(ax, ch)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        for f, lab_f in zip(feats, labels):
            fig, axes = plt.subplots(1, 2, figsize=(42, 15))
            for ax, (lab, color, shades, name) in zip(axes, sets):
                sub = df.loc[df["label"] == lab]
                m, v, w = sub[mass].to_numpy(float), sub[f].to_numpy(float), _w(sub)
                w = np.ones(len(m)) if w is None else w
                ok = np.isfinite(v) & np.isfinite(m)
                m, v, w = m[ok], v[ok], w[ok]
                if len(m) < 10 * n_slices:
                    ax.set_visible(False)
                    continue
                lo, hi = np.quantile(m, [0.002, 0.998])
                e = np.linspace(lo, hi, 41)
                q = np.unique(np.quantile(v, np.linspace(0, 1, n_slices + 1)))
                idx = np.clip(np.searchsorted(q, v, side="right") - 1, 0, len(q) - 2)
                top = 0.0
                for k in range(len(q) - 1):
                    sel = idx == k
                    if sel.sum() < 10:
                        continue
                    h = np.histogram(m[sel], e, weights=w[sel])[0]
                    h = h / max(h.sum(), 1e-12)
                    top = max(top, float(h.max()))
                    ax.stairs(h, e, color=shades[k % len(shades)], lw=4,
                              label=f"{q[k]:.3g} $<$ {lab_f} $<$ {q[k + 1]:.3g}")
                ax.set_xlim(e[0], e[-1])
                ax.set_ylim(0, 1.6 * top if top > 0 else 1.0)
                ax.set_xlabel(r"$m(B)$ [MeV/$c^2$]")
                ax.set_ylabel("normalised entries")
                ax.legend(loc="upper left", fontsize=FS - 14, title=f"{name}: $\\rho$ = {_wcorr(v, m, w):+.3f}",
                          title_fontsize=FS - 12, frameon=True, facecolor="white", framealpha=0.9)
                header(ax, ch, data=lab == 0, fontsize=FS - 4)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"  -> {path}")
    return {f: {"signal": rho[1][i], "sideband": rho[0][i]} for i, f in enumerate(feats)}


def features(st, ch, df, feats, cfg, out, n_bins=50, n_cols=3):
    """Grade com um painel por variavel: sinal (MC com o peso do treino) x sideband, normalizados."""
    n_rows = -(-len(feats) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(st.figsize[0] * n_cols, st.figsize[1] * n_rows), squeeze=False)
    panels = []
    for ax, f in zip(axes.flat, feats):
        spec = cfg["feature_cfg"].get(f) or {}
        vals = df[f].to_numpy(dtype=float)
        rng = spec.get("range") or (float(np.nanpercentile(vals, 0.5)), float(np.nanpercentile(vals, 99.5)))
        edges = np.linspace(rng[0], rng[1], n_bins + 1)
        centers = 0.5 * (edges[1:] + edges[:-1])
        handles, curves, drawn = [], [], []
        for lab, c, filled in ((1, SIG_C, True), (0, BKG_C, False)):
            sub = df.loc[df["label"] == lab]
            h, _ = np.histogram(sub[f].to_numpy(dtype=float), bins=edges, weights=_w(sub))
            h = h / max(h.sum(), 1e-12)
            if filled:
                ax.stairs(h, edges, fill=True, color=c, alpha=FILL_ALPHA, lw=0)
            ax.stairs(h, edges, color=c, lw=3.6)
            handles.append(_hist_handle(c, filled))
            curves.append((ax, centers, h))
            drawn.append(h)
        if spec.get("log_y"):
            ax.set_yscale("log")
            _log_headroom(ax, drawn, frac=0.3)
        else:
            top = max(d.max() for d in drawn)
            ax.set_ylim(0, 1.25 * top if top > 0 else 1.0)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
        ax.set_xlim(rng)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4), useOffset=False, useMathText=True)
        _header(ax, ch, fontsize=st.font["title"] + 4)
        ax.set_xlabel(feature_label(f, cfg), fontsize=st.font["label"] + 8)
        ax.set_ylabel("Normalised entries", fontsize=st.font["label"] + 8)
        ax.tick_params(axis="both", which="major", labelsize=st.font["tick"] + 10)
        panels.append((ax, handles, curves))
    for ax in list(axes.flat)[len(feats):]:
        ax.set_visible(False)
    plotkit.fold_offset_into_label(fig, *[ax for ax, _, _ in panels])
    fig.tight_layout(h_pad=2.5, w_pad=2.5)
    for ax, handles, curves in panels:
        plotkit.place_legend(fig, ax, handles, [f"{SIG_NAME} (MC)", f"{BKG_NAME} (data)"], curves, areas=curves,
                             fontsize=st.font["legend"] + 12, frameon=True, framealpha=0.9)
    _save(fig, os.path.join(out, f"FEATURES_{ch}.pdf"), tight=False)


# ------------------------------------------------------------------------------------------------------ apply

def mva_output(st, ch, s_data, m_data, s_mc, bmin, out, n_bins=50):
    """Score: MC de sinal, sideband (m > bmin) e todo o dado."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers, widths = 0.5 * (edges[1:] + edges[:-1]), np.diff(edges)
    fig, ax = plt.subplots(figsize=st.figsize)
    handles, labels, curves, areas, drawn = [], [], [], [], []
    bkg_label = rf"{BKG_NAME} ($m > {bmin / 1e3:g}$ GeV/$c^2$)"
    for arr, name, c, filled in ((s_mc, "Signal MC", SIG_C, True), (s_data[m_data > bmin], bkg_label, BKG_C, False)):
        h, _ = np.histogram(arr, bins=edges, density=True)
        if filled:
            ax.stairs(h, edges, fill=True, color=c, alpha=FILL_ALPHA, lw=0)
        ax.stairs(h, edges, color=c, lw=3.6)
        handles.append(_hist_handle(c, filled))
        labels.append(name)
        (areas if filled else curves).append((ax, centers, h))
        drawn.append(h)
    counts, _ = np.histogram(s_data, bins=edges)
    norm = max(len(s_data), 1) * widths
    handles.append(ax.errorbar(centers, counts / norm, yerr=np.sqrt(counts) / norm, fmt="o", color="black",
                               markersize=8, elinewidth=2.0))
    labels.append("Data")
    curves.append((ax, centers, counts / norm))
    drawn.append(counts / norm)
    ax.set_yscale("log")
    _log_headroom(ax, drawn)
    st.style_axes(ax, title=st.decay(ch), xlabel="BDT probability", ylabel="Density", legend_loc=None)
    ax.set_xlim(0, 1)
    fig.tight_layout()
    plotkit.place_legend(fig, ax, handles, labels, curves, areas=areas, fontsize=st.font["legend"], frameon=True,
                         framealpha=0.9)
    return _save(fig, os.path.join(out, f"MVA_OUTPUT_{ch}.pdf"), tight=False)


# -------------------------------------------------------------------------------------------------- threshold

XLABEL_CUT = "BDT probability cut"


def efficiency(st, ch, rows, out, branch, cut, is_manual):
    """Eficiencia do sinal (MC) e da sideband x corte, com a linha do corte escolhido."""
    fig, ax = plt.subplots(figsize=st.figsize)
    cuts = [r["cut"] for r in rows]
    eff_s, eff_b = [r["frac_MC"] for r in rows], [r["frac_B"] for r in rows]
    l_s, = ax.plot(cuts, eff_s, color=SIG_C, lw=4.4)
    l_b, = ax.plot(cuts, eff_b, color=BKG_C, lw=4.4)
    vline = ax.axvline(cut, color="black", ls="--", lw=2.6, alpha=0.85, zorder=5)
    st.style_axes(ax, title=st.decay(ch), xlabel=XLABEL_CUT, ylabel="Efficiency", legend_loc=None)
    st.padded_xlim(ax, (min(cuts + [cut]), max(cuts + [cut])), frac=0.04)
    fig.tight_layout()
    plotkit.place_legend(fig, ax, [l_s, l_b, vline],
                         ["Signal MC", "Sideband", f"{'Chosen' if is_manual else 'Best'} cut at {cut:.2f}"],
                         [(ax, cuts, eff_s), (ax, cuts, eff_b), (ax, [cut, cut], ax.get_ylim())],
                         fontsize=st.font["legend"], frameon=True, framealpha=0.9)
    return _save(fig, os.path.join(out, f"EFFICIENCY_{ch}_{branch}.pdf"), tight=False)


def signal_vs_background(st, ch, eff_b, eff_s, point, out, branch, cut, is_manual):
    """Curva tipo ROC: eficiencia do sinal (MC, eixo y) x eficiencia do fundo (sideband, eixo x) varrendo o corte,
    com o ponto do corte escolhido."""
    fig, ax = plt.subplots(figsize=st.figsize)
    l_c, = ax.plot(eff_b, eff_s, color="black", lw=4.4)
    l_d, = ax.plot([0, 1], [0, 1], color="black", ls=":", lw=2.4)
    pt, = ax.plot([point[0]], [point[1]], marker="*", ms=34, color=TRAIN_C, mec="black", mew=1.6,
                  ls="none", zorder=6)
    st.style_axes(ax, title=st.decay(ch), xlabel="Background efficiency (sideband)", ylabel="Signal efficiency (MC)",
                  legend_loc=None)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, 1.12)
    fig.tight_layout()
    tag = "Chosen" if is_manual else "Best"
    plotkit.place_legend(fig, ax, [l_c, pt, l_d],
                         ["BDT cut scan",
                          rf"{tag} cut {cut:.2f}: $\varepsilon_S$ = {point[1]:.3f}, $\varepsilon_B$ = {point[0]:.3f}",
                          "Random"],
                         [(ax, eff_b, eff_s), (ax, [point[0], point[0]], [point[1], point[1]]), (ax, [0, 1], [0, 1])],
                         fontsize=st.font["legend"], frameon=True, framealpha=0.9)
    return _save(fig, os.path.join(out, f"SIG_VS_BKG_EFF_{ch}_{branch}.pdf"), tight=False)


def comb_efficiency(st, ch, rows, out, branch, cut):
    """Eficiencia do corte no combinatorio SOB O PICO (fit do dado em cada corte) x na sideband alta, com a do
    sinal (MC) de referencia."""
    fig, ax = plt.subplots(figsize=st.figsize)
    cuts = [r["cut"] for r in rows]
    eff_s, eff_win, eff_side = [r["frac_MC"] for r in rows], [r["frac_comb_window"] for r in rows], [r["frac_B"] for r in rows]
    l_s, = ax.plot(cuts, eff_s, color=SIG_C, lw=4.4)
    l_w, = ax.plot(cuts, eff_win, color=BKG_C, lw=4.4)
    l_b, = ax.plot(cuts, eff_side, color=BKG_C, lw=4.4, ls="--")
    vline = ax.axvline(cut, color="black", ls=":", lw=2.6, alpha=0.85, zorder=5)
    st.style_axes(ax, title=st.decay(ch), xlabel=XLABEL_CUT, ylabel="Efficiency", legend_loc=None)
    st.padded_xlim(ax, (min(cuts + [cut]), max(cuts + [cut])), frac=0.04)
    ax.set_ylim(0, 1.25 * max(max(eff_s), max(eff_win), max(eff_side)))
    fig.tight_layout()
    plotkit.place_legend(fig, ax, [l_s, l_w, l_b, vline],
                         ["Signal MC", "Comb. under the peak (fit)", "Comb. in the sideband", f"Cut at {cut:.2f}"],
                         [(ax, cuts, eff_s), (ax, cuts, eff_win), (ax, cuts, eff_side), (ax, [cut, cut], ax.get_ylim())],
                         fontsize=st.font["legend"], frameon=True, framealpha=0.9)
    return _save(fig, os.path.join(out, f"COMB_EFF_{ch}_{branch}.pdf"), tight=False)


def fom_purity(st, ch, rows, out, branch):
    """FOM (eixo esquerdo) + pureza (eixo direito) x corte, com a FOM maxima marcada. So os cortes com S > 0 e B > 0
    (no fim da varredura o MC ou a sideband zeram, e a pureza viraria 0 ou 1 sem sentido); folga em cima da FOM e o
    eixo da pureza na faixa dela."""
    fig, ax1 = plt.subplots(figsize=st.figsize)
    rows = [r for r in rows if r.get("S", 1.0) > 0 and r.get("B", 1.0) > 0] or rows
    cuts = np.array([r["cut"] for r in rows])
    foms = np.array([r["FOM"] for r in rows])
    purities = np.array([r["purity"] for r in rows])
    c_max = float(cuts[int(np.argmax(foms))])
    l1, = ax1.plot(cuts, foms, color="black", lw=4.4)
    ax1.set_ylabel(r"FOM $= S/\sqrt{S+B}$", fontsize=st.font["label"], color="black")
    ax1.tick_params(axis="y", labelcolor="black", labelsize=st.font["tick"])
    ax1.set_ylim(0.0, 1.3 * float(foms.max()) if foms.max() > 0 else 1.0)
    vline = ax1.axvline(c_max, color="black", ls="--", lw=2.6, alpha=0.85, zorder=5)
    ax2 = ax1.twinx()
    l2, = ax2.plot(cuts, purities, color=EXTRA_C, lw=4.4)
    p_lo, p_hi = float(purities.min()), float(purities.max())
    p_span = max(p_hi - p_lo, 1e-3)
    ax2.set_ylim(max(0.0, p_lo - 0.15 * p_span), p_hi + 0.45 * p_span)
    ax2.set_ylabel(r"Purity $= S/(S+B)$", fontsize=st.font["label"], color=EXTRA_C)
    ax2.tick_params(axis="y", labelcolor=EXTRA_C, labelsize=st.font["tick"])
    _header(ax1, ch, fontsize=st.font["title"])
    ax1.set_xlabel(XLABEL_CUT, fontsize=st.font["label"])
    ax1.tick_params(axis="x", labelsize=st.font["tick"])
    st.padded_xlim(ax1, (float(cuts.min()), float(cuts.max())), frac=0.04)
    fig.tight_layout()
    plotkit.place_legend(fig, ax2, [l1, l2, vline], ["FOM", "Purity", f"Max FOM at {c_max:.2f}"],
                         [(ax1, cuts, foms), (ax2, cuts, purities), (ax1, [c_max, c_max], ax1.get_ylim())],
                         fontsize=st.font["legend"], frameon=True, framealpha=0.9)
    return _save(fig, os.path.join(out, f"FOM_PURITY_{ch}_{branch}.pdf"), tight=False)
