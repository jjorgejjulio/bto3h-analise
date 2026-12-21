"""Plots do treino (variaveis, correlacao, overtraining, ROC, importancia) e da FOM."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, C_SIG, C_MC, C_BKG = "#2C3E50", "#2a78d6", "#1baf7a", "#e34948"
XF_COLORS = ["#eda100", "#8e44ad", "#e87ba4"]


def _style(cfg):
    p = cfg.get("plots") or {}
    fs = int(p.get("font_size", 28))
    plt.rcParams.update({"font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs + 2, "legend.fontsize": fs - 6,
                         "xtick.labelsize": fs - 4, "ytick.labelsize": fs - 4, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "legend.frameon": False,
                         "lines.linewidth": 3, "axes.linewidth": 1.5})
    return fs


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def training(cfg, ch, df, ot, evals, out):
    """FEATURES (label/range/log_y de mva.features), CORRELATION, OVERTRAINING, ROC e LEARNING."""
    from sklearn.metrics import roc_curve
    from . import config
    _style(cfg)
    specs = config.feature_specs(cfg)
    feats = list(specs)
    sig, bkg = df[df["label"] == 1], df[df["label"] == 0]

    ncol = 4
    nrow = -(-len(feats) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(12 * ncol, 10 * nrow), squeeze=False)
    for ax, f in zip(axs.flat, feats):
        sp = specs[f]
        allv = np.r_[sig[f].to_numpy(float), bkg[f].to_numpy(float)]
        rng = sp.get("range") or np.nanpercentile(allv, [0.5, 99.5])
        e = np.linspace(float(rng[0]), float(rng[1]), 51)
        for d, col, lab in ((bkg, C_BKG, "background"), (sig, C_SIG, "signal MC")):
            ax.hist(np.clip(d[f], e[0], e[-1]), e, density=True, histtype="step", lw=3, color=col, label=lab)
        ax.set_xlabel(sp.get("label") or f)
        if sp.get("log_y"):
            ax.set_yscale("log")
    for ax in axs.flat[len(feats):]:
        ax.set_axis_off()
    axs.flat[0].legend()
    _save(fig, os.path.join(out, f"FEATURES_{ch.name}.pdf"))

    fig, axs = plt.subplots(1, 2, figsize=(32, 14))
    for ax, d, title in ((axs[0], sig, "signal MC"), (axs[1], bkg, "background")):
        cm = d[feats].sample(min(len(d), 50000), random_state=1).rank().corr().to_numpy()
        im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(feats)))
        ax.set_yticks(range(len(feats)))
        ax.set_xticklabels(feats, rotation=60, ha="right")
        ax.set_yticklabels(feats)
        for i in range(len(feats)):
            for j in range(len(feats)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center")
        ax.set_title(f"Spearman: {title}")
        plt.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, os.path.join(out, f"CORRELATION_{ch.name}.pdf"))

    e = np.linspace(0, 1, 41)
    c, wd = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    fig, ax = plt.subplots(figsize=(16, 12))
    for lab, col in ((0, C_BKG), (1, C_SIG)):
        a = ot[(ot["set"] == "train") & (ot["label"] == lab)]["score"].to_numpy()
        b = ot[(ot["set"] == "test") & (ot["label"] == lab)]["score"].to_numpy()
        h, _ = np.histogram(a, e)
        ht, _ = np.histogram(b, e)
        ax.stairs(h / (len(a) * wd), e, color=col, lw=3, label=f"train {'signal' if lab else 'background'}")
        ax.errorbar(c, ht / (len(b) * wd), yerr=np.sqrt(ht) / (len(b) * wd), fmt="o", color=col,
                    label=f"test {'signal' if lab else 'background'}")
    ax.set_yscale("log")
    ax.set_xlabel("BDT score")
    ax.set_ylabel("density")
    ax.set_title(ch.decay)
    ax.legend(loc="upper center", ncol=2)
    _save(fig, os.path.join(out, f"OVERTRAINING_{ch.name}.pdf"))

    fig, ax = plt.subplots(figsize=(14, 13))
    test = df[np.isfinite(df["score_test"])]
    fpr, tpr, _ = roc_curve(test["label"], test["score_test"])
    ax.plot(tpr, 1 - fpr, color=INK, lw=4)
    ax.set_xlabel("signal efficiency")
    ax.set_ylabel("background rejection")
    ax.set_title(ch.decay)
    ax.grid(True, ls=":", alpha=0.4)
    _save(fig, os.path.join(out, f"ROC_{ch.name}.pdf"))

    fig, ax = plt.subplots(figsize=(16, 12))
    for k, ev in evals.items():
        ll = ev["result"]["validation_1"]["logloss"]
        ax.plot(np.arange(1, len(ll) + 1), ll, lw=2.5, label=k)
        ax.axvline(ev["n_trees"], ls=":", color="grey")
    ax.set_xlabel("trees")
    ax.set_ylabel("validation log loss")
    ax.legend()
    _save(fig, os.path.join(out, f"LEARNING_{ch.name}.pdf"))


def mva_output(cfg, ch, s_mc, s_data, m_data, bmin, out, n_bins=50):
    """MVA_OUTPUT: score do MC de sinal (no intervalo do fit), da sideband (m > bmin) e de todo o dado (log)."""
    _style(cfg)
    e = np.linspace(0.0, 1.0, n_bins + 1)
    c, wd = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    fig, ax = plt.subplots(figsize=(16, 12))
    h, _ = np.histogram(s_mc, e, density=True)
    ax.stairs(h, e, fill=True, color=C_SIG, alpha=0.25, lw=0)
    ax.stairs(h, e, color=C_SIG, lw=3.5, label="signal MC")
    h, _ = np.histogram(s_data[m_data > bmin], e, density=True)
    ax.stairs(h, e, color=C_BKG, lw=3.5, label=rf"data, $m > {bmin:.0f}$ MeV/$c^2$")
    n, _ = np.histogram(s_data, e)
    norm = max(len(s_data), 1) * wd
    ax.errorbar(c, n / norm, yerr=np.sqrt(n) / norm, fmt="o", color=INK, ms=7, label="data")
    ax.set_yscale("log")
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y, hi_y * 30)
    ax.set_xlim(0, 1)
    ax.set_xlabel("BDT probability")
    ax.set_ylabel("density")
    ax.set_title(ch.decay)
    ax.legend(loc="upper center", ncol=2)
    _save(fig, os.path.join(out, f"MVA_OUTPUT_{ch.name}.pdf"))


def threshold(cfg, ch, sc, ib, cut, out, m_d=None, s_d=None, sc_eff=None, roc=None, mva_out=None):
    """FOM e pureza (sc), eficiencias (sc_eff, a varredura inteira; padrao = sc), eficiencia do sinal x do fundo (roc =
    (eff_fundo, eff_sinal, ponto do corte), numa grade fina), a saida do BDT (mva_out) e a massa sem/com o corte."""
    _style(cfg)
    if mva_out is not None:
        mva_output(cfg, ch, *mva_out, out)
        _style(cfg)
    # FOM + pureza como no Analysis/MVA: so os cortes com S > 0 e B > 0, folga em cima da FOM e o eixo da pureza na
    # faixa dela
    ok = (sc["S"] > 0) & (sc["B"] > 0)
    sf = sc[ok] if ok.any() else sc
    cuts, foms, pur = sf["cut"].to_numpy(float), sf["FoM"].to_numpy(float), sf["purity"].to_numpy(float)
    best = float(sc["cut"][ib])
    fig, ax = plt.subplots(figsize=(16, 12))
    l1, = ax.plot(cuts, foms, "-", color=INK, lw=4.4)
    ax.set_ylim(0.0, 1.3 * float(foms.max()) if foms.max() > 0 else 1.0)
    vl = ax.axvline(best, color="black", ls="--", lw=2.6, alpha=0.85)
    ax2 = ax.twinx()
    l2, = ax2.plot(cuts, pur, "-", color=C_SIG, lw=4.4)
    p_lo, p_hi = float(pur.min()), float(pur.max())
    p_span = max(p_hi - p_lo, 1e-3)
    ax2.set_ylim(max(0.0, p_lo - 0.15 * p_span), p_hi + 0.45 * p_span)
    ax.set_xlabel("BDT probability cut")
    ax.set_ylabel(r"FOM $= S/\sqrt{S+B}$", color=INK)
    ax2.set_ylabel(r"Purity $= S/(S+B)$", color=C_SIG)
    ax2.tick_params(axis="y", labelcolor=C_SIG)
    ax.set_title(ch.decay)
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend([l1, l2, vl], ["FOM", "Purity", f"Max FOM at {best:.2f}"], loc="upper left", frameon=True,
              framealpha=0.9)
    _save(fig, os.path.join(out, f"FOM_{ch.name}.pdf"))

    se = sc if sc_eff is None else sc_eff
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.plot(se["cut"], se["eff_sig"], "o-", color=C_MC, lw=4, label="signal (MC)")
    ax.plot(se["cut"], se["eff_sideband"], "s-", color=C_BKG, lw=4, label="sideband")
    ax.axvline(cut, color="#eda100", ls=":", lw=3)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("BDT cut")
    ax.set_ylabel("efficiency")
    ax.legend(loc="lower left")
    _save(fig, os.path.join(out, f"EFFICIENCY_{ch.name}.pdf"))

    # tipo ROC: eficiencia do sinal (MC) x eficiencia do fundo (sideband) varrendo o corte, com o ponto do corte
    if roc is not None:
        eb, es, (xb, ys) = np.asarray(roc[0], float), np.asarray(roc[1], float), roc[2]
    else:
        c_arr = np.asarray(se["cut"], float)
        o = np.argsort(c_arr)
        eb, es = np.asarray(se["eff_sideband"], float), np.asarray(se["eff_sig"], float)
        xb, ys = float(np.interp(cut, c_arr[o], eb[o])), float(np.interp(cut, c_arr[o], es[o]))
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.plot(eb, es, "-", color=INK, lw=4, label="BDT cut scan")
    ax.plot([0, 1], [0, 1], ":", color="0.55", lw=2.5, label="random")
    ax.plot([xb], [ys], "*", color="#eda100", ms=32, mec="black", ls="none",
            label=rf"cut {cut:.2f}: $\varepsilon_S$ = {ys:.3f}, $\varepsilon_B$ = {xb:.3f}")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("background efficiency (sideband)")
    ax.set_ylabel("signal efficiency (MC)")
    ax.set_title(ch.decay)
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="lower right")
    _save(fig, os.path.join(out, f"SIG_VS_BKG_EFF_{ch.name}.pdf"))

    if m_d is None or s_d is None:
        return
    lo, _ = ch.fit_range
    fig, axs = plt.subplots(1, 2, figsize=(34, 13))
    for ax, log in zip(axs, (False, True)):
        e = np.linspace(lo, np.percentile(m_d, 99.5) if log else min(5800.0, np.percentile(m_d, 99.5)), 121)
        h0, _ = np.histogram(m_d, e)
        h1, _ = np.histogram(m_d[s_d > cut], e)
        ax.stairs(h0, e, fill=True, color=C_SIG, alpha=0.2)
        ax.stairs(h0, e, color=INK, lw=3, label="before the BDT")
        ax.stairs(h1, e, color=C_BKG, lw=3.5, label=f"BDT > {cut:.2f}")
        if log:
            ax.set_yscale("log")
        ax.set_xlabel(ch.mass_label + r" [MeV/$c^2$]")
        ax.set_ylabel("candidates")
        ax.legend(loc="upper right")
    _save(fig, os.path.join(out, f"MASS_{ch.name}.pdf"))
