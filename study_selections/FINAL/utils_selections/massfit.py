"""Fits de massa NAO binados em numpy + iminuit (sem zfit), em MeV/c^2."""

import numpy as np

NGRID = 4001
_trapz = getattr(np, "trapezoid", None) or np.trapz

DOUBLE_CB_PARS = ("mu", "sigma1", "alpha1", "n1", "sigma2", "alpha2", "n2", "f")


def crystal_ball(x, mu, sigma, alpha, n):
    """CB nao normalizada. alpha < 0 = cauda a direita (|alpha|), como RooCBShape/zfit."""
    x = np.asarray(x, dtype=float)
    t = (x - mu) / sigma
    if alpha < 0:
        t = -t
    a = abs(alpha)
    out = np.exp(-0.5 * t * t)
    tail = t < -a
    if np.any(tail):
        log_a = n * np.log(n / a) - 0.5 * a * a
        b = n / a - a
        out = out.copy()
        out[tail] = np.exp(log_a - n * np.log(b - t[tail]))
    return out


def gauss(x, mu, sigma):
    t = (np.asarray(x, dtype=float) - mu) / sigma
    return np.exp(-0.5 * t * t)


def _norm(fn, lo, hi, *p):
    g = np.linspace(lo, hi, NGRID)
    val = _trapz(fn(g, *p), g)
    return val if val > 0 else np.inf


def double_cb_pdf(x, lo, hi, mu, sigma1, alpha1, n1, sigma2, alpha2, n2, f):
    c1 = crystal_ball(x, mu, sigma1, alpha1, n1) / _norm(crystal_ball, lo, hi, mu, sigma1, alpha1, n1)
    c2 = crystal_ball(x, mu, sigma2, alpha2, n2) / _norm(crystal_ball, lo, hi, mu, sigma2, alpha2, n2)
    return f * c1 + (1.0 - f) * c2


def double_cb_components(x, lo, hi, mu, sigma1, alpha1, n1, sigma2, alpha2, n2, f):
    c1 = crystal_ball(x, mu, sigma1, alpha1, n1) / _norm(crystal_ball, lo, hi, mu, sigma1, alpha1, n1)
    c2 = crystal_ball(x, mu, sigma2, alpha2, n2) / _norm(crystal_ball, lo, hi, mu, sigma2, alpha2, n2)
    return {"CB1": f * c1, "CB2": (1.0 - f) * c2}


def exponential_pdf(x, lo, hi, lam):
    x = np.asarray(x, dtype=float)
    if abs(lam) < 1e-12:
        return np.full_like(x, 1.0 / (hi - lo))
    return lam * np.exp(lam * (x - lo)) / np.expm1(lam * (hi - lo))


def sigma_eff_double(f, s1, s2):
    return float(np.sqrt(f * s1 * s1 + (1.0 - f) * s2 * s2))


def chi2_ndf(m, pdf_values_fn, lo, hi, nbins, n_par, n_total=None):
    """Pearson chi2/ndf binado (so bins com esperado > 0)."""
    counts, edges = np.histogram(m, bins=nbins, range=(lo, hi))
    centers = 0.5 * (edges[1:] + edges[:-1])
    width = edges[1] - edges[0]
    expected = (n_total if n_total is not None else len(m)) * width * pdf_values_fn(centers)
    ok = expected > 0
    chi2 = float(np.sum((counts[ok] - expected[ok]) ** 2 / expected[ok]))
    ndf = int(ok.sum()) - int(n_par)
    return chi2 / ndf if ndf > 0 else float("nan"), chi2, ndf


def fit_double_cb(m, lo, hi, mass_guess, bounds, n_retries=6, seed=42):
    """Fit nao estendido de CB+CB. bounds: {par."""
    from iminuit import Minuit

    m = np.asarray(m, dtype=float)
    m = m[(m > lo) & (m < hi)]
    b = {k: list(v) for k, v in bounds.items()}
    b["mu"] = [mass_guess, mass_guess - 80.0, mass_guess + 80.0]
    rng = np.random.default_rng(seed)

    def nll(mu, sigma1, alpha1, n1, sigma2, alpha2, n2, f):
        p = double_cb_pdf(m, lo, hi, mu, sigma1, alpha1, n1, sigma2, alpha2, n2, f)
        return -np.sum(np.log(np.clip(p, 1e-300, None)))

    best = None
    for attempt in range(max(1, int(n_retries))):
        start = {}
        for k in DOUBLE_CB_PARS:
            g, lo_k, hi_k = b[k]
            if attempt:
                g = float(np.clip(g + rng.normal(0, 0.25) * (hi_k - lo_k) * 0.5, lo_k + 1e-6 * abs(hi_k - lo_k),
                                  hi_k - 1e-6 * abs(hi_k - lo_k)))
            start[k] = g
        mi = Minuit(nll, **start)
        mi.errordef = Minuit.LIKELIHOOD
        for k in DOUBLE_CB_PARS:
            mi.limits[k] = (b[k][1], b[k][2])
        mi.migrad(ncall=20000)
        if mi.valid:
            mi.hesse()
        if best is None or (mi.valid and (not best.valid or mi.fval < best.fval - 1e-6)):
            best = mi
        if best.valid and not best.fmin.has_parameters_at_limit and attempt >= 1:
            break
    vals = {k: float(best.values[k]) for k in DOUBLE_CB_PARS}
    errs = {k: float(best.errors[k]) for k in DOUBLE_CB_PARS}
    cov = None
    if best.covariance is not None:
        cov = [[float(best.covariance[i, j]) for j in range(len(DOUBLE_CB_PARS))] for i in range(len(DOUBLE_CB_PARS))]
    at_limit = [k for k in DOUBLE_CB_PARS
                if abs(vals[k] - b[k][1]) < 1e-3 * abs(b[k][2] - b[k][1]) or abs(vals[k] - b[k][2]) < 1e-3 * abs(b[k][2] - b[k][1])]
    pars = [vals[k] for k in DOUBLE_CB_PARS]
    red, chi2, ndf = chi2_ndf(m, lambda x: double_cb_pdf(x, lo, hi, *pars), lo, hi, 80, len(DOUBLE_CB_PARS))
    return {"values": vals, "errors": errs, "covariance": cov, "parameter_order": list(DOUBLE_CB_PARS),
            "valid": bool(best.valid), "edm": float(best.fmin.edm), "fval": float(best.fval),
            "parameters_at_limit": at_limit, "chi2_ndf": red, "chi2": chi2, "ndf": ndf,
            "n_events": int(len(m)), "range_mev": [float(lo), float(hi)], "mass_guess_mev": float(mass_guess),
            "sigma_eff_mev": sigma_eff_double(vals["f"], vals["sigma1"], vals["sigma2"])}


def plot_fit(path, m, lo, hi, total_fn, components, title, xlabel, stats_lines, nbins=80, weights=None,
             data_label=None, channel=None):
    """Distribuicao + curvas (normalizadas ao numero de eventos) + pulls. components: [(label, fn)].
    title vai na primeira linha da caixa de texto; com weights (sWeights) o cabecalho e 'LHCb unofficial'."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plotting import FS, PEAK_COLORS, apply_lhcb_style, bin_ylabel, header

    apply_lhcb_style()
    m = np.asarray(m, dtype=float)
    sel = (m > lo) & (m < hi)
    w = None if weights is None else np.asarray(weights, dtype=float)[sel]
    m = m[sel]
    counts, edges = np.histogram(m, bins=nbins, range=(lo, hi), weights=w)
    err = np.sqrt(np.histogram(m, bins=nbins, range=(lo, hi), weights=None if w is None else w ** 2)[0])
    centers = 0.5 * (edges[1:] + edges[:-1])
    width = edges[1] - edges[0]
    n_tot = float(len(m) if w is None else w.sum())
    xg = np.linspace(lo, hi, 800)

    fig, (ax, axp) = plt.subplots(2, 1, figsize=(16, 14), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    ax.errorbar(centers, counts, yerr=err, fmt="o", color="black", ms=7, lw=2,
                label=data_label or ("MC" if weights is None else "Data (sWeights)"))
    ax.plot(xg, n_tot * width * total_fn(xg), color="black", lw=4, label="Total fit")
    for i, (lab, fn) in enumerate(components):
        ax.plot(xg, n_tot * width * fn(xg), ls="--", lw=3, color=PEAK_COLORS[i % len(PEAK_COLORS)], label=lab)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1.45 * max(float((counts + err).max()), 1.0))
    ax.set_ylabel(bin_ylabel(round(width, 2)))
    ax.legend(loc="upper right", fontsize=FS - 10)
    chi2 = [x for x in stats_lines if "ndf" in x]
    rest = [x for x in stats_lines if "ndf" not in x]
    ax.text(0.03, 0.96, "\n".join(chi2 + ([title] if title else []) + rest), transform=ax.transAxes, va="top",
            fontsize=FS - 12)
    header(ax, channel, data=weights is not None)
    pred = n_tot * width * total_fn(centers)
    pull = np.divide(counts - pred, err, out=np.zeros_like(pred), where=err > 0)
    axp.bar(centers, pull, width=width, color="#1f4fd8")
    axp.axhline(0, color="black", lw=1.5)
    axp.set_ylim(-5, 5)
    axp.set_ylabel("Pull")
    axp.set_xlabel(xlabel)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
