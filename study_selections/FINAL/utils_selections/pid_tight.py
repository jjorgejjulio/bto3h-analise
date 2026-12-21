"""PID tight com as variaveis por traco (configs/pid_tight/pid_tight.yaml explica o metodo): leitura, modelo de massa,
ajustes (MC de sinal, MC de misID, dado), varredura da FOM e a escolha do corte. Os plots estao em plot_pid_tight.py."""

import os

import numpy as np
import yaml

from . import channels as chreg
from . import datasets, masses, parallel, pid_vars

CONFIG_PATH = os.path.join(datasets.FINAL_DIR, "configs", "pid_tight", "pid_tight.yaml")
OPTIONS = ("free_tails", "free_n", "free_widths", "comb", "peak_shift", "peak_scale", "peak_stretch")
SIG_PARS = ["mu", "s1", "aL", "nL", "s2", "aR", "nR", "s3", "f1", "g"]
TPL_PARS = ["mu", "s1", "aL", "nL", "s2", "aR", "nR", "f"]
M_B = chreg.B_MASS_MEV
TREE = "DecayTree"


def load_config(path=None):
    with open(path or CONFIG_PATH) as f:
        return yaml.safe_load(f) or {}


def t_grid(cfg):
    g = cfg["t_grid"]
    fine, f_step, step = float(g["fine_until"]), float(g["fine_step"]), float(g["step"])
    return np.unique(np.round(np.r_[np.linspace(0.0, fine, int(round(fine / f_step)) + 1),
                                    np.linspace(fine, 1.0, int(round((1.0 - fine) / step)) + 1)], 6))


def peak_sources(channel, model=None, xf=None):
    """Origens dos peakings do ajuste: crossfeed.yaml use_in_fits, restrito aos peaks do fit_models.yaml."""
    from fits import model_config

    ch = chreg.get(channel).name
    model = model or model_config.channel_model(ch, "pid_tight")
    if xf is None:
        with open(model_config.CROSSFEED_PATH) as f:
            xf = yaml.safe_load(f) or {}
    allowed = model.get("peaks")
    return [s for s in chreg.ordered(xf.get("use_in_fits", {}).get(ch) or []) if allowed is None or s in allowed]


class Setup:
    """Tudo o que o estudo de um canal precisa saber antes de ler os dados."""

    def __init__(self, channel, cfg=None, paths_config=None):
        from fits import model_config

        self.ch = chreg.get(channel).name
        self.cfg = cfg or load_config()
        self.paths_config = paths_config
        self.species = chreg.get(self.ch).species
        self.has_k, self.has_pi = "K" in self.species, "PI" in self.species
        self.mixed = self.has_k and self.has_pi
        self.T = t_grid(self.cfg)
        self.model = model_config.channel_model(self.ch, "pid_tight")
        with open(model_config.CROSSFEED_PATH) as f:
            self.xf = yaml.safe_load(f) or {}
        self.fit_range = (float(model_config.fit_window_mev(self.ch, "pid_tight")[0]), float(self.cfg["fit_hi_mev"]))
        mw = datasets.mass_windows(paths_config, channel=self.ch)
        self.sideband = tuple(float(x) for x in mw["sideband"])
        self.extra = [(int(i), str(v), str(op), float(x)) for i, v, op, x in (self.cfg.get("extra_tight") or {}).get(self.ch, [])]
        opts = {**(self.model.get("options") or {}), **(self.cfg.get("extra_options") or {}).get(self.ch, {})}
        self.opts = {k: v for k, v in opts.items() if k in OPTIONS and v}
        self.comb2 = self.opts.get("comb") == "exp2"
        self.peaks = peak_sources(self.ch, self.model, self.xf)
        self.pair_cfg = {s: self.xf["fit"]["pairs"][f"{s}_{self.ch}"] for s in self.peaks}
        self.tight = pid_vars.tight_variables(self.ch)
        self.mass = masses.channel_mass(self.ch)
        self.bins = {k: float(v) for k, v in self.cfg["bins_mev"].items()}

    def plateau(self):
        return float((self.cfg.get("plateau_at") or {}).get(self.ch, self.cfg["plateau"]))


def edges_of(lo, hi, width):
    return np.linspace(lo, hi, max(int(round((hi - lo) / width)), 1) + 1)


def centers(e):
    return 0.5 * (e[1:] + e[:-1])


def cb(x, mu, s, a, n, side):
    t = side * (x - mu) / s
    out = np.exp(-0.5 * t * t)
    tail = t < -a
    out[tail] = (n / a) ** n * np.exp(-0.5 * a * a) * (n / a - a - t[tail]) ** (-n)
    return out


def gauss(x, mu, s):
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


def binned(f, edges, sub=12):
    e = np.asarray(edges, float)
    w = np.diff(e)
    x = e[:-1, None] + (np.arange(sub) + 0.5)[None, :] / sub * w[:, None]
    return f(x).mean(axis=1) * w


def mixture(funcs, fracs, edges, lo, hi):
    fe = np.linspace(lo, hi, 721)
    return sum(w * binned(f, edges) / binned(f, fe).sum() for f, w in zip(funcs, fracs))


def nll(n, mu):
    mu = np.maximum(mu, 1e-300)
    pos = n > 0
    return float(np.sum(mu - n) + np.sum(n[pos] * np.log(n[pos] / mu[pos])))


def chi2_ndf(n, mu, npar):
    ok = mu > 0
    return float(np.sum((n[ok] - mu[ok]) ** 2 / mu[ok]) / max(int(ok.sum()) - npar, 1))


def _perturbed(start, names, limits, attempt):
    if attempt == 0:
        return list(start)
    sign = 1 if attempt % 2 else -1
    frac = min(0.25 * ((attempt + 1) // 2), 0.45)
    out = []
    for s, k in zip(start, names):
        lo, hi = limits.get(k, (None, None))
        if k.startswith("N") or lo is None or hi is None:
            out.append(s)
        else:
            pad = 1e-3 * (hi - lo)
            out.append(min(max(s + sign * frac * (hi - lo), lo + pad), hi - pad))
    return out


def run_minuit(fcn, start, names, limits, tries):
    from iminuit import Minuit

    best = None
    for attempt in range(tries):
        mi = Minuit(fcn, np.asarray(_perturbed(start, names, limits, attempt), float), name=names)
        mi.errordef = Minuit.LIKELIHOOD
        for k, v in limits.items():
            if k in names:
                mi.limits[k] = v
        mi.migrad(ncall=200000)
        if not mi.valid:
            mi.simplex(ncall=100000)
            mi.migrad(ncall=200000)
        if best is None or (mi.valid, -mi.fval) > (best.valid, -best.fval):
            best = mi
        if mi.valid:
            break
    best.hesse()
    at_limit = [k for k in names if k in limits and limits[k][0] is not None and limits[k][1] is not None
                and min(abs(best.values[k] - limits[k][0]), abs(best.values[k] - limits[k][1]))
                < 1e-3 * (limits[k][1] - limits[k][0])]
    return ({k: float(best.values[k]) for k in names}, {k: float(best.errors[k]) for k in names}, bool(best.valid),
            at_limit)


def sig_fracs(v):
    f2 = (1.0 - v["f1"]) * v["g"]
    return v["f1"], f2, 1.0 - v["f1"] - f2


def sig_funcs(v, scale=1.0, mu=None):
    m = v["mu"] if mu is None else mu
    return [lambda x: cb(x, m, scale * v["s1"], v["aL"], v["nL"], 1),
            lambda x: cb(x, m, scale * v["s2"], v["aR"], v["nR"], -1),
            lambda x: gauss(x, m, scale * v["s3"])]


def signal_shape(v, edges, lo, hi, scale=1.0, mu=None):
    return mixture(sig_funcs(v, scale, mu), sig_fracs(v), edges, lo, hi)


def sigma_eff(v, scale=1.0):
    f1, f2, f3 = sig_fracs(v)
    return scale * float(np.sqrt(f1 * v["s1"] ** 2 + f2 * v["s2"] ** 2 + f3 * v["s3"] ** 2))


def peak_funcs(v):
    return [lambda x: cb(x, v["mu"], v["s1"], v["aL"], v["nL"], 1), lambda x: cb(x, v["mu"], v["s2"], v["aR"], v["nR"], -1)]


def peak_shape(v, edges, lo, hi):
    return mixture(peak_funcs(v), [v["f"], 1.0 - v["f"]], edges, lo, hi)


# ---------------------------------------------------------------------------------------------------------- leitura

def tight_columns(setup):
    return [v for vs in setup.tight.values() for v in vs]


def min_over(arrs, names):
    return np.min([np.asarray(arrs[n], float) for n in names], axis=0) if names else None


def extra_columns(setup):
    return [f"p{i}_{v}" for i, v, _, _ in setup.extra]


def extra_terms(setup):
    return [f"p{i}_{v} {op} {x:.6g}" for i, v, op, x in setup.extra]


def view(arrs, setup):
    """{"m", "k", "p"}: massa do canal e o MENOR P<i>_PID_KPI dos kaons / P<i>_PID_PIK dos pions de cada candidato
    ("todos os kaons > t" = "menor > t"); especie ausente = 2 (passa qualquer corte). Quem falha os cortes extra_tight
    fica com k = p = -1 (falha qualquer corte)."""
    m = np.asarray(arrs[setup.mass], float)
    k = min_over(arrs, setup.tight.get("K", []))
    p = min_over(arrs, setup.tight.get("PI", []))
    k = np.full(len(m), 2.0) if k is None else k
    p = np.full(len(m), 2.0) if p is None else p
    ok = np.ones(len(m), bool)
    for i, v, op, x in setup.extra:
        val = np.asarray(arrs[f"p{i}_{v}"], float)
        ok &= (val < x) if op == "<" else (val > x)
    return {"m": m, "k": np.where(ok, k, -1.0), "p": np.where(ok, p, -1.0)}


def base_cut(setup, x):
    """Ponto mais solto da varredura: nos canais com extra_tight, so os cortes extra; nos outros, tudo."""
    if not setup.extra:
        return np.ones(len(x["m"]), bool)
    return (x["k"] > setup.T[0]) & (x["p"] > setup.T[0])


def read_inputs(setup, results_root=None):
    """DATA (dado L2), SIG (MC de sinal L2, truth matched) e TPL (cross-feed study de cada peaking)."""
    pc = setup.paths_config
    probnn = [f"p{i}_PROBNN_{v}" for v in ("K", "PI") for i in (1, 2, 3)]
    cols = list(dict.fromkeys([setup.mass] + tight_columns(setup) + extra_columns(setup)))
    files = {kind: datasets.point_files(setup.ch, "L2", kind, results_root, pc) for kind in ("data", "mc")}
    for kind, fs in files.items():
        missing = [f for f in fs if not os.path.exists(f)]
        if missing:
            raise FileNotFoundError(f"{setup.ch} L2 ({kind}): faltam {missing} -- rode a selecao antes")
    d = parallel.read(files["data"], list(dict.fromkeys(cols + probnn)), TREE)
    data = view(d, setup)
    data["q"] = np.stack([np.asarray(d[c], np.float32) for c in probnn], axis=1)
    sig = view(parallel.read(files["mc"], cols, TREE), setup)
    tpl = {}
    for s in setup.peaks:
        path = datasets.crossfeed_sample_path(s, setup.ch, "study", pc)
        if not os.path.exists(path):
            raise FileNotFoundError(f"cross-feed {s} -> {setup.ch} (study) nao existe: {path} -- rode o crossfeed antes")
        t = view(parallel.read([path], cols, TREE), setup)
        lo, hi = (float(x) for x in setup.pair_cfg[s]["range_mev"])
        keep = (t["m"] > lo) & (t["m"] < hi)
        tpl[s] = {k: v[keep] for k, v in t.items()}
    return data, sig, tpl


# ------------------------------------------------------------------------------------------------------------ fits

def fit_signal_mc(setup, sig):
    lo, hi = setup.fit_range
    e = edges_of(lo, hi, setup.bins["mc"])
    n = np.histogram(sig["m"], e)[0].astype(float)
    r = {k: [1e3 * x for x in v] for k, v in setup.model["signal_mc_fit_ranges"].items()}
    names = ["N"] + SIG_PARS
    start = [n.sum(), M_B, r["sigma1"][0], 1.5, 2.0, r["sigma2"][0], 1.5, 2.0, r["sigma3"][0], 0.4, 0.5]
    limits = {"N": (0.0, 2.0 * n.sum()), "mu": (M_B - 60.0, M_B + 70.0), "s1": tuple(r["sigma1"][1:]), "aL": (0.1, 5.0),
              "nL": (0.1, 25.0), "s2": tuple(r["sigma2"][1:]), "aR": (0.1, 5.0), "nR": (0.1, 25.0),
              "s3": tuple(r["sigma3"][1:]), "f1": (0.01, 0.9), "g": (0.0, 1.0)}

    def expected(p):
        return p[0] * signal_shape(dict(zip(SIG_PARS, p[1:])), e, lo, hi)

    v, err, ok, lim = run_minuit(lambda p: nll(n, expected(p)), start, names, limits, int(setup.cfg["n_tries"]))
    sv = {k: v[k] for k in SIG_PARS}
    fe = edges_of(lo, hi, float(setup.cfg["smooth_mev"]))
    k = setup.bins["mc"] / (fe[1] - fe[0])
    comps = [k * v["N"] * f * binned(fn, fe) / binned(fn, np.linspace(lo, hi, 721)).sum()
             for fn, f in zip(sig_funcs(sv), sig_fracs(sv))]
    mu = expected([v[k_] for k_ in names])
    return {"v": sv, "N": v["N"], "err": err, "valid": ok, "at_limit": lim, "n": n, "edges": e, "comps": comps,
            "x": centers(fe), "curve": k * v["N"] * signal_shape(sv, fe, lo, hi), "sigma_eff": sigma_eff(sv),
            "chi2": chi2_ndf(n, mu, len(names))}


def fit_template(setup, src, tpl):
    pc = setup.pair_cfg[src]
    lo, hi = (float(x) for x in pc["range_mev"])
    e = edges_of(lo, hi, setup.bins["template"])
    n = np.histogram(tpl["m"], e)[0].astype(float)
    if n.sum() < setup.xf["fit"]["min_events"]:
        return {"used": False, "n": n, "edges": e, "N": float(n.sum())}
    b, g = setup.xf["fit"]["bounds"], float(pc["mass_guess_mev"])
    names = ["N"] + TPL_PARS
    start = [n.sum(), g, b["sigma1"][0], b["alpha1"][0], b["n1"][0], b["sigma2"][0], -b["alpha2"][0], b["n2"][0], b["f"][0]]
    limits = {"N": (0.0, 2.0 * n.sum()), "mu": (g - 80.0, g + 80.0), "s1": tuple(b["sigma1"][1:]),
              "aL": tuple(b["alpha1"][1:]), "nL": tuple(b["n1"][1:]), "s2": tuple(b["sigma2"][1:]),
              "aR": (-b["alpha2"][2], -b["alpha2"][1]), "nR": tuple(b["n2"][1:]), "f": tuple(b["f"][1:])}

    def expected(p):
        return p[0] * peak_shape(dict(zip(TPL_PARS, p[1:])), e, lo, hi)

    v, err, ok, lim = run_minuit(lambda p: nll(n, expected(p)), start, names, limits,
                                 int(setup.xf["fit"].get("n_retries", setup.cfg["n_tries"])))
    mu = expected([v[k] for k in names])
    fe = edges_of(lo, hi, float(setup.cfg["smooth_mev"]))
    tv = {k: v[k] for k in TPL_PARS}
    return {"used": True, "v": tv, "N": float(n.sum()), "valid": ok, "at_limit": lim, "n": n, "edges": e,
            "x": centers(fe), "curve": v["N"] * peak_shape(tv, fe, lo, hi) * setup.bins["template"] / (fe[1] - fe[0]),
            "chi2": chi2_ndf(n, mu, len(names))}


def option_specs(setup, mcfit, peaks):
    o = setup.opts
    ob = {**setup.model["option_bounds"], **(setup.cfg.get("bound_override") or {}).get(setup.ch, {})}
    sv = mcfit["v"]
    specs = []

    def add(name, g, lo, hi):
        pad = 1e-3 * (hi - lo)
        specs.append((name, min(max(g, lo + pad), hi - pad), lo, hi))

    if o.get("free_tails"):
        add("aL", sv["aL"], ob["alpha1"][1], ob["alpha1"][2])
        add("aR", sv["aR"], -ob["alpha2"][2], -ob["alpha2"][1])
    if o.get("free_n"):
        add("nL", sv["nL"], ob["n1"][1], ob["n1"][2])
        add("nR", sv["nR"], ob["n2"][1], ob["n2"][2])
    if o.get("free_widths"):
        add("k1", *ob["k1"])
        add("k2", *ob["k2"])
    if setup.comb2:
        add("lam2", *ob["lambda2"])
        add("fexp", *ob["f_exp"])
    if peaks:
        shift = [1e3 * x for x in ob["peak_shift"]]
        if o.get("peak_shift") == "each":
            for s in peaks:
                add(f"shift_{s}", *shift)
        elif o.get("peak_shift"):
            add("shift", *shift)
        if o.get("peak_scale"):
            add("pscale", *ob["peak_scale"])
        if o.get("peak_stretch"):
            add("stretch", *ob["peak_stretch"])
    return specs


def signal_v(sv, p):
    v = dict(sv)
    for k in ("aL", "aR", "nL", "nR"):
        if k in p:
            v[k] = p[k]
    for i in (1, 2):
        if f"k{i}" in p:
            v[f"s{i}"] = v[f"s{i}"] * p[f"k{i}"]
    return v


def peak_v(tfit, s, p):
    v = dict(tfit[s]["v"])
    v["mu"] = M_B + p.get("stretch", 1.0) * (v["mu"] - M_B) + p.get(f"shift_{s}", p.get("shift", 0.0))
    v["s1"], v["s2"] = v["s1"] * p.get("pscale", 1.0), v["s2"] * p.get("pscale", 1.0)
    return v


def fit_data(setup, data, mcfit, tfit, cut=None, win=None):
    """Sinal (forma do MC; media, escala comum das larguras e as opcoes do canal livres) + peakings (forma do MC de
    misID) + combinatorio, binado (Poisson). Devolve tambem a janela (win dado: a mesma) e S, comb e peakings dentro
    dela. Sem corte: o ponto mais solto da varredura (base_cut)."""
    lo, hi = setup.fit_range
    e = edges_of(lo, hi, setup.bins["fit"])
    m = data["m"][base_cut(setup, data) if cut is None else cut]
    n = np.histogram(m, e)[0].astype(float)
    N = n.sum()
    sv = mcfit["v"]
    peaks = [s for s in setup.peaks if tfit[s]["used"]]
    fr = {k: list(v) for k, v in setup.model["fit_ranges"].items()}
    specs = option_specs(setup, mcfit, peaks)
    tol = float(setup.cfg["mu_tol_mev"])
    names = ["Ns", "mu", "rs", "Nc", "lam"] + [f"Np_{s}" for s in peaks] + [x[0] for x in specs]
    start = [0.3 * N, sv["mu"], fr["res_scale"][0], 0.6 * N, fr["lambda"][0]] + [0.05 * N] * len(peaks) + [x[1] for x in specs]
    limits = {"Ns": (0.0, 1.5 * N), "mu": (max(1e3 * fr["mu"][1], sv["mu"] - tol), min(1e3 * fr["mu"][2], sv["mu"] + tol)),
              "rs": tuple(fr["res_scale"][1:]), "Nc": (0.0, 1.5 * N), "lam": tuple(fr["lambda"][1:]),
              **{f"Np_{s}": (0.0, 1.5 * N) for s in peaks}, **{x[0]: (x[2], x[3]) for x in specs}}

    def comb_funcs(p):
        f = [lambda x: np.exp(p["lam"] * (x - lo) / 1000.0)]
        if setup.comb2:
            f.append(lambda x: np.exp(p["lam2"] * (x - lo) / 1000.0))
        return f, ([p["fexp"], 1.0 - p["fexp"]] if setup.comb2 else [1.0])

    def parts(p, edges):
        out = {"signal": p["Ns"] * signal_shape(signal_v(sv, p), edges, lo, hi, p["rs"], p["mu"])}
        for s in peaks:
            out[s] = p[f"Np_{s}"] * peak_shape(peak_v(tfit, s, p), edges, lo, hi)
        out["comb"] = p["Nc"] * mixture(*comb_funcs(p), edges, lo, hi)
        return out

    v, err, ok, lim = run_minuit(lambda a: nll(n, sum(parts(dict(zip(names, a)), e).values())), start, names, limits,
                                 int(setup.cfg["n_tries"]))
    se = sigma_eff(signal_v(sv, v), v["rs"])
    ws = float(setup.cfg["win_sigma"])
    win = np.array([v["mu"] - ws * se, v["mu"] + ws * se]) if win is None else np.asarray(win, float)
    inwin = {k: float(x.sum()) for k, x in parts(v, np.linspace(win[0], win[1], 241)).items()}
    pe = edges_of(lo, hi, setup.bins["plot"])
    fine = edges_of(lo, hi, float(setup.cfg["smooth_mev"]))
    return {"v": v, "err": err, "valid": ok, "at_limit": lim, "peaks": peaks, "win": win, "sigma_eff": se,
            "chi2": chi2_ndf(n, sum(parts(v, e).values()), len(names)),
            "S0": inwin["signal"], "Bc": inwin["comb"], "Pw": {s: inwin[s] for s in peaks},
            "P": sum(inwin[s] for s in peaks),
            "plot_edges": pe, "plot_n": np.histogram(m, pe)[0].astype(float), "plot_x": centers(fine),
            "plot_parts": {key: val * setup.bins["plot"] / (fine[1] - fine[0]) for key, val in parts(v, fine).items()}}


# ------------------------------------------------------------------------------------------------------ varredura

def _tbin(T, a):
    return np.searchsorted(T, a, side="left")


def passing(T, mk, mp, mbin, nbins):
    """Contagens que passam (t_K, t_pi) para TODOS os pontos do grid, por bin de massa (somas cumulativas)."""
    nt = len(T)
    idx = (mbin.astype(np.int64) * (nt + 1) + _tbin(T, mk)) * (nt + 1) + _tbin(T, mp)
    h = np.bincount(idx, minlength=nbins * (nt + 1) ** 2).reshape(nbins, nt + 1, nt + 1)
    return h[:, ::-1, ::-1].cumsum(1).cumsum(2)[:, ::-1, ::-1][:, 1:, 1:].astype(float)


def sideband_edges(setup):
    return edges_of(*setup.sideband, setup.bins["sideband"])


def scan(setup, data, sig, tpl, dfit):
    """FOM em cada ponto (t_K, t_pi): os N_T^2 ajustes exponenciais da sideband (Poisson binado, Newton) de uma vez."""
    T, cfg = setup.T, setup.cfg
    sbe = sideband_edges(setup)
    insb = (data["m"] >= sbe[0]) & (data["m"] < sbe[-1])
    n = passing(T, data["k"][insb], data["p"][insb], np.searchsorted(sbe, data["m"][insb], side="right") - 1, len(sbe) - 1)
    inw = (sig["m"] > dfit["win"][0]) & (sig["m"] < dfit["win"][1]) & base_cut(setup, sig)
    eff_s = passing(T, sig["k"][inw], sig["p"][inw], np.zeros(int(inw.sum()), np.int64), 1)[0] / max(int(inw.sum()), 1)
    x = ((0.5 * (sbe[1:] + sbe[:-1]) - sbe[0]) / 100.0)[:, None, None]
    b = np.full(n.shape[1:], dfit["v"]["lam"] / 10.0)
    a = np.log(np.maximum(n.sum(0), 0.5) / np.exp(b * x).sum(0))
    for _ in range(int(cfg["n_newton"])):
        mu = np.exp(np.clip(a + b * x, -700.0, 700.0))
        r = mu - n
        ga, gb = r.sum(0), (x * r).sum(0)
        iaa = mu.sum(0) + 1e-12
        iab = (x * mu).sum(0)
        ibb = (x * x * mu).sum(0) + 1e-12
        det = iaa * ibb - iab ** 2
        a = np.clip(a + np.clip(-(ibb * ga - iab * gb) / det, -2.0, 2.0), -50.0, 50.0)
        b = np.clip(b + np.clip(-(iaa * gb - iab * ga) / det, -1.0, 1.0), -30.0, 30.0)
    u0, u1 = (dfit["win"] - sbe[0]) / 100.0
    bs = np.where(np.abs(b) > 1e-9, b, 1e-9)
    B_sb = np.exp(a) * 100.0 * (np.exp(bs * u1) - np.exp(bs * u0)) / bs / (sbe[1] - sbe[0])
    eff_pk = {}
    for src in dfit["peaks"]:
        t = tpl[src]
        w = (t["m"] > dfit["win"][0]) & (t["m"] < dfit["win"][1]) & base_cut(setup, t)
        if w.sum() < setup.xf["fit"]["min_events"]:
            w = base_cut(setup, t)
        eff_pk[src] = passing(T, t["k"][w], t["p"][w], np.zeros(int(w.sum()), np.int64), 1)[0] / max(int(w.sum()), 1)
    B_comb = B_sb
    B_pk = sum((dfit["Pw"][src] * eff_pk[src] for src in dfit["peaks"]), np.zeros_like(B_sb))
    B = B_comb + (B_pk if cfg["b_peaking"] else 0.0)
    S = dfit["S0"] * eff_s
    fom = S / np.sqrt(np.maximum(S + B, 1e-12))
    valid = (n.sum(0) >= int(cfg["n_sideband_min"])) & (eff_s >= float(cfg["eff_signal_min"])) & np.isfinite(fom)
    return {"fom": fom, "fom_comb": S / np.sqrt(np.maximum(S + B_comb, 1e-12)), "S": S, "B": B, "B_comb": B_comb,
            "B_pk": B_pk, "eff_pk": eff_pk, "B_sb": B_sb, "eff_s": eff_s, "nsb": n.sum(0),
            "valid": valid, "a": a, "b": b}


def choose(setup, r):
    """(corte (i_K, i_pi), maximo, regiao do plato, regra)."""
    from scipy import ndimage

    T, ch, cfg = setup.T, setup.ch, setup.cfg
    z = np.where(r["valid"], r["fom"], -np.inf)
    misid_max = (cfg.get("misid_max") or {}).get(ch)
    if misid_max is not None:
        ratio = r["B_pk"] / np.maximum(r["S"], 1e-12)
        okm = ratio <= float(misid_max)
        if not (okm & np.isfinite(z)).any():
            okm = ratio <= np.min(np.where(np.isfinite(z), ratio, np.inf)) * (1 + 1e-9)
        z = np.where(okm, z, -np.inf)
    best = np.unravel_index(np.argmax(z), z.shape)
    lab, _ = ndimage.label(z >= setup.plateau() * z[best])
    region = lab == lab[best]
    force = (cfg.get("cut_force") or {}).get(ch)
    if force:
        return (tuple(int(np.argmin(np.abs(T - float(force[sp])))) if sp in force else 0 for sp in ("K", "PI")),
                best, region, "fixed")
    if ch in (cfg.get("plateau_end") or []):
        return np.unravel_index(np.argmin(np.where(region, r["B"], np.inf)), z.shape), best, region, "plateau"
    if ch in (cfg.get("at_max") or []):
        return best, best, region, "max"
    if ch in (cfg.get("plateau_min_b") or []):
        return np.unravel_index(np.argmin(np.where(region, r["B"], np.inf)), z.shape), best, region, "plateau"
    if not ((setup.has_k and region[0, :].any()) or (setup.has_pi and region[:, 0].any())):
        return best, best, region, "max"
    if setup.mixed:
        l = int(np.where(region.any(0))[0].max())
        ks = np.where(region[:, l])[0]
        return (int(ks[np.argmin(np.abs(ks - best[0]))]), l), best, region, "plateau"
    return np.unravel_index(np.argmin(np.where(region, r["B"], np.inf)), z.shape), best, region, "plateau"


def cut_values(setup, ij):
    k, l = ij
    out = {}
    if setup.has_k:
        out["K"] = float(setup.T[k])
    if setup.has_pi:
        out["PI"] = float(setup.T[l])
    return out


def expression(setup, ij):
    """Corte aplicado no L3: todos os tracos de cada especie acima do mesmo t, mais os cortes extra_tight."""
    t = cut_values(setup, ij)
    return " && ".join([f"{v} > {t[sp]:.6g}" for sp in ("K", "PI") if sp in t for v in setup.tight[sp]]
                       + extra_terms(setup))


def passes(setup, d, ij):
    k, l = ij
    return (d["k"] > setup.T[k]) & (d["p"] > setup.T[l])
