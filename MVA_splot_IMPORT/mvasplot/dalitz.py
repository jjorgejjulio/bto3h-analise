"""Variaveis do Dalitz a partir dos momentos dos tracos e a razao do Dalitz com/sem o corte do BDT.

O dado vai no Dalitz normal (m^2_low x m^2_high quando o par do SDP e identico) e o MC no square Dalitz (m', theta');
cada bin da razao e dividido pela eficiencia total (1 = o corte nao esculpe o Dalitz)."""

import os
from contextlib import contextmanager

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from . import config, kinematics

GEV2 = 1e-6
UNIT = r" [GeV$^2/c^4$]"


def variables(df, cfg, ch):
    """DP_S12/DP_S13/DP_S23 (GeV^2), DP_SLOW/DP_SHIGH (par do SDP com o terceiro traco), SQDP_MPRIME e SQDP_THETA
    (theta' dobrado no par identico), com a massa do proprio candidato."""
    m = dict(zip((1, 2, 3), ch.masses))
    a, b, c = ch.pair[0], ch.pair[1], ch.third
    p = {i: np.column_stack([df[config.branch(cfg, "track_momentum", ch.name, i=i, c=x)].to_numpy(float) for x in "XYZ"])
         for i in (1, 2, 3)}
    E = {i: np.sqrt((p[i] ** 2).sum(1) + m[i] ** 2) for i in (1, 2, 3)}
    s = {(i, j): (E[i] + E[j]) ** 2 - ((p[i] + p[j]) ** 2).sum(1) for i, j in ((1, 2), (1, 3), (2, 3))}

    def S(i, j):
        return s[tuple(sorted((i, j)))]
    mb = np.sqrt(np.clip(sum(s.values()) - sum(v ** 2 for v in ch.masses), 0, None))
    sa, sb, sc = ch.sq
    with np.errstate(invalid="ignore", divide="ignore"):
        mp, tp, _ = kinematics.calculate_kinematics(S(sa, sb), S(sa, sc), mb, m[sa], m[sb], m[sc])
    tp = np.nan_to_num(tp, nan=0.5)
    return {"DP_S12": S(1, 2) * GEV2, "DP_S13": S(1, 3) * GEV2, "DP_S23": S(2, 3) * GEV2,
            "DP_SLOW": np.minimum(S(a, c), S(b, c)) * GEV2, "DP_SHIGH": np.maximum(S(a, c), S(b, c)) * GEV2,
            "SQDP_MPRIME": mp, "SQDP_THETA": np.minimum(tp, 1 - tp) if ch.fold else tp}


def _pair_tex(cfg, ch, i, j):
    def one(k):
        sp, q = ch.species[k - 1], ch.charges[k - 1]
        return cfg.get("latex", {}).get(sp, sp) + ("^{+}" if q > 0 else "^{-}")
    return "".join(one(k) for k in sorted((i, j)))


def axes(cfg, ch, window_mev):
    """{"dalitz": (x, y), "square": (x, y)}, {nome: rotulo}, {nome: intervalo}."""
    m = dict(zip((1, 2, 3), ch.masses))
    a, b, c = ch.pair[0], ch.pair[1], ch.third
    mb = float(cfg["b_mass_mev"]) + float(window_mev)
    labels = {f"DP_S{i}{j}": rf"$m^2({_pair_tex(cfg, ch, i, j)})$" + UNIT for i, j in ((1, 2), (1, 3), (2, 3))}

    def top(i, j):
        k = ({1, 2, 3} - {i, j}).pop()
        return (mb - m[k]) ** 2 * GEV2
    ranges = {f"DP_S{i}{j}": (0.0, top(i, j)) for i, j in ((1, 2), (1, 3), (2, 3))}
    if ch.fold:
        nx, ny = "DP_SLOW", "DP_SHIGH"
        labels[nx] = rf"$m^2_{{\rm low}}({_pair_tex(cfg, ch, a, c)})$" + UNIT
        labels[ny] = rf"$m^2_{{\rm high}}({_pair_tex(cfg, ch, a, c)})$" + UNIT
        total = mb ** 2 + sum(v ** 2 for v in ch.masses)
        ranges[nx] = (0.0, (total - (m[a] + m[b]) ** 2) / 2.0 * GEV2)
        ranges[ny] = (0.0, (mb - min(m[a], m[b])) ** 2 * GEV2)
    else:
        partner = a if ch.charges[a - 1] != ch.charges[c - 1] else b
        nx = f"DP_S{min(a, b)}{max(a, b)}"
        ny = f"DP_S{min(c, partner)}{max(c, partner)}"
    labels["SQDP_MPRIME"] = r"$m'$" if ch.fold else rf"$m'_{{{min(ch.sq[:2])}{max(ch.sq[:2])}}}$"
    labels["SQDP_THETA"] = r"$\theta'_{\rm folded}$" if ch.fold else r"$\theta'$"
    ranges["SQDP_MPRIME"], ranges["SQDP_THETA"] = (0.0, 1.0), (0.0, 0.5 if ch.fold else 1.0)
    return {"dalitz": (nx, ny), "square": ("SQDP_MPRIME", "SQDP_THETA")}, labels, ranges


@contextmanager
def _style():
    try:
        import mplhep as hep
    except ImportError:
        yield
        return
    with plt.style.context(hep.style.LHCb2), \
            plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]}):
        yield


def _eff_bin(X, w, passa, edges, n_min=30):
    """N_depois / N_antes do corte por bin (a eficiencia do bin, entre 0 e 1) e o erro binomial; bins com
    N_eff < n_min mascarados. Com w = 1, conta candidatos."""
    def h(sel, ww):
        return np.histogramdd(X[sel], edges, weights=ww)[0]
    tot, w2t = h(slice(None), w), h(slice(None), w ** 2)
    pas, w2p = h(passa, w[passa]), h(passa, w[passa] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        eff = pas / tot
        neff = tot ** 2 / w2t
        err = np.sqrt(np.clip(w2p * (1 - eff) ** 2 + (w2t - w2p) * eff ** 2, 0, None)) / tot
        err = np.maximum(err, 1.0 / neff)
    bad = ~(neff >= n_min) | ~(tot > 0) | ~np.isfinite(eff)
    return np.ma.masked_where(bad, eff), np.ma.masked_where(bad, err)


def _chi2_flat(r, er, ref=1.0):
    return float((((r - ref) / er) ** 2).sum() / max(r.count(), 1))


def _chi2_dm(a, b):
    (ra, ea), (rb, eb) = a, b
    q = (ra - rb) ** 2 / (ea ** 2 + eb ** 2)
    return float(q.sum() / max(q.count(), 1))


def _ratio_norm(eps, z):
    """Cores da razao (cmap RdBu): 1 = azul-marinho; abaixo vai clareando ate o branco na eficiencia total e
    fica cada vez mais vermelho; a escala vai ate 1, porque a razao depois/antes nunca passa de 1."""
    from matplotlib.colors import TwoSlopeNorm
    lo, hi = max(0.0, eps - z), 1.0
    if eps >= hi:
        hi = eps + 1e-6
    return TwoSlopeNorm(vcenter=eps, vmin=min(lo, eps - 1e-6), vmax=hi)


def _plot_cut_hist(path, ch, samples, names, labels, ranges, cut_label, eps, nbins, window_mev):
    """As 4 variaveis do Dalitz em 1D, antes e depois do corte, com a razao depois/antes embaixo: uma pagina para o
    dado e outra para o MC (candidatos sem peso, na janela de massa)."""
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with PdfPages(path) as pdf:
        for k in ("data", "mc"):
            tag, cols, w, passa = samples[k]
            fig, axs = plt.subplots(2, len(names), figsize=(12 * len(names), 22), sharex="col",
                                    gridspec_kw={"height_ratios": [3, 1.4]})
            for j, c in enumerate(names):
                x = np.asarray(cols[c], float)
                e = np.linspace(*ranges[c], int(nbins) + 1)
                cen = 0.5 * (e[1:] + e[:-1])
                h0, _ = np.histogram(x, e, weights=w)
                h1, _ = np.histogram(x[passa], e, weights=w[passa])
                ax = axs[0, j]
                ax.stairs(h0, e, color="#0b1d51", lw=4, label="no MVA cut")
                ax.stairs(h1, e, color="#e34948", lw=4, label=cut_label)
                ax.set_ylim(0, 1.35 * max(float(h0.max()), 1.0))
                ax.set_xlim(e[0], e[-1])
                ax.set_ylabel("candidates", fontsize=42)
                ax.tick_params(axis="both", which="major", labelsize=34)
                ax.legend(fontsize=32, loc="upper right")
                r, er = _eff_bin(x[:, None], w, passa, [e])
                ok = ~np.ma.getmaskarray(r)
                ax = axs[1, j]
                ax.errorbar(cen[ok], r.data[ok], er.data[ok], fmt="o", color="k", ms=11, lw=3, capsize=0)
                ax.axhline(eps[k], color="0.4", ls="--", lw=3)
                vals = list(r.data[ok] - er.data[ok]) + list(r.data[ok] + er.data[ok]) + [eps[k]]
                lo, hi = min(vals), max(vals)
                span = max(hi - lo, 0.01)
                ax.set_ylim(lo - 0.15 * span, hi + 0.15 * span)
                ax.set_xlabel(labels[c], fontsize=42)
                ax.set_ylabel("after / before", fontsize=38)
                ax.tick_params(axis="both", which="major", labelsize=34)
            fig.suptitle(rf"{ch.decay}: {tag}, $|m - m_B| < {window_mev:g}$ MeV$/c^2$", fontsize=46)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            pdf.savefig(fig)
            plt.close(fig)
    return path


def plot_cut_ratio(cfg, ch, samples, cut_label, out_2d, out_1d, window_mev=50.0, bins=(100, 50), ratio_bins=(25, 24),
                   bins_1d=20, out_hist=None):
    """Dalitz antes e depois do corte e a razao N_depois/N_antes por bin (a eficiencia do corte no bin: nunca passa
    de 1; branco = a eficiencia total). samples = {"data": (rotulo, cols, pesos, passa), "mc": (...)}, cols com as
    colunas de variables() (pesos 1 = candidatos sem peso). out_1d: a razao em 1D, dado e MC; out_hist: as 4
    variaveis antes e depois do corte, com a razao embaixo. -> linhas da tabela (chi2/ndf contra a eficiencia total;
    nos plots nao vai chi2)."""
    axes_of, labels, ranges = axes(cfg, ch, window_mev)
    kind_of = {"data": "dalitz", "mc": "square"}
    eps = {k: float(w[p].sum() / w.sum()) for k, (_, _, w, p) in samples.items()}
    rows, maps = [], {}
    for k, (tag, cols, w, passa) in samples.items():
        kind = kind_of[k]
        nx, ny = axes_of[kind]
        nb = int(ratio_bins[0 if kind == "dalitz" else 1])
        nby = nb // 2 if (ch.fold and kind == "square") else nb
        edges = [np.linspace(*ranges[nx], nb + 1), np.linspace(*ranges[ny], nby + 1)]
        X = np.column_stack([np.asarray(cols[nx], float), np.asarray(cols[ny], float)])
        maps[k] = (X, edges) + _eff_bin(X, w, passa, edges)
    devs = np.concatenate([np.abs(v[2].compressed() - eps[k]) for k, v in maps.items()])
    v = max(float(np.percentile(devs, 95)) if devs.size else 0.0, 1e-3)
    p10 = 10 ** np.floor(np.log10(v))
    z = float(np.ceil(v / p10) * p10)
    with _style():
        fig, axs = plt.subplots(2, 3, figsize=(48, 28))
        for row, (k, (tag, cols, w, passa)) in enumerate(samples.items()):
            kind = kind_of[k]
            nx, ny = axes_of[kind]
            X, edges, r, er = maps[k]
            tail = " (Dalitz)" if kind == "dalitz" else " (SDP)"
            rng = [ranges[nx], ranges[ny]]
            nbx = int(bins[0]) if kind == "dalitz" else int(bins[1])
            nbd = [nbx, nbx // 2 if (ch.fold and kind == "square") else nbx]
            for col, (sel, title) in enumerate(((slice(None), f"{tag}, no MVA cut"), (passa, f"{tag}, {cut_label}"))):
                ax = axs[row, col]
                hh, xe, ye = np.histogram2d(X[sel, 0], X[sel, 1], bins=nbd, range=rng, weights=w[sel])
                mesh = ax.pcolormesh(xe, ye, np.ma.masked_less_equal(hh, 0).T, cmap="viridis", norm=LogNorm())
                plt.colorbar(mesh, ax=ax).ax.tick_params(labelsize=40)
                ax.set_title(title + tail, fontsize=40)
            ax = axs[row, 2]
            mesh = ax.pcolormesh(edges[0], edges[1], r.T, cmap="RdBu", norm=_ratio_norm(eps[k], z))
            cb = plt.colorbar(mesh, ax=ax)
            cb.ax.tick_params(labelsize=40)
            cb.set_label(r"$N_{\rm after}\,/\,N_{\rm before}$", fontsize=40)
            ax.set_title(f"{tag}, after / before cut{tail}", fontsize=40)
            for ax in axs[row]:
                ax.set_xlim(*ranges[nx])
                ax.set_ylim(*ranges[ny])
                ax.set_box_aspect(1)
                ax.set_xlabel(labels[nx], fontsize=42)
                ax.set_ylabel(labels[ny], fontsize=42)
                ax.tick_params(axis="both", which="major", labelsize=36)
            rows.append({"map": "Dalitz" if kind == "dalitz" else "SDP", "sample": k, "eps_total": eps[k],
                         "bins": int(r.count()), "chi2_ndf_vs_eps_total": _chi2_flat(r, er, eps[k])})
        fig.tight_layout()
        os.makedirs(os.path.dirname(out_2d) or ".", exist_ok=True)
        fig.savefig(out_2d)
        plt.close(fig)

        names = list(axes_of["dalitz"]) + list(axes_of["square"])
        fig, axs = plt.subplots(2, 2, figsize=(32, 28))
        for ax, c in zip(axs.flat, names):
            e = np.linspace(*ranges[c], int(bins_1d) + 1)
            cen = 0.5 * (e[1:] + e[:-1])
            res1, vals = {}, []
            for k, color, mk in (("data", "k", "o"), ("mc", "#0b1d51", "s")):
                tag, cols, w, passa = samples[k]
                r, er = _eff_bin(np.asarray(cols[c], float)[:, None], w, passa, [e])
                res1[k] = (r, er)
                ok = ~np.ma.getmaskarray(r)
                ax.errorbar(cen[ok], r.data[ok], er.data[ok], fmt=mk, color=color, ms=14, lw=3, capsize=0, label=tag)
                ax.axhline(eps[k], color=color, ls="--", lw=3, alpha=0.7)
                vals += list(r.data[ok] - er.data[ok]) + list(r.data[ok] + er.data[ok]) + [eps[k]]
            lo_y, hi_y = min(vals), max(vals)
            span = max(hi_y - lo_y, 0.01)
            ax.set_ylim(lo_y - 0.1 * span, hi_y + 0.6 * span)
            ax.set_xlim(e[0], e[-1])
            ax.set_xlabel(labels[c], fontsize=45)
            ax.set_ylabel(r"$N_{\rm after}\,/\,N_{\rm before}$", fontsize=45)
            ax.tick_params(axis="both", which="major", labelsize=36)
            ax.legend(fontsize=32, loc="upper center", ncol=2)
            rows.append({"map": f"1D {c}", "sample": "data / mc / data vs mc", "eps_total": None, "bins": int(bins_1d),
                         "chi2_ndf_vs_eps_total": [_chi2_flat(*res1["data"], eps["data"]),
                                                   _chi2_flat(*res1["mc"], eps["mc"]),
                                                   _chi2_dm(res1["data"], res1["mc"])]})
        fig.suptitle(f"{ch.decay}: {cut_label}, efficiency per bin (after / before; dashed = total)", fontsize=46)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out_1d)
        plt.close(fig)

        if out_hist:
            _plot_cut_hist(out_hist, ch, samples, names, labels, ranges, cut_label, eps, 2 * int(bins_1d), window_mev)
    return rows
