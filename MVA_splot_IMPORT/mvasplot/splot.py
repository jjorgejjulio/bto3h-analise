"""sPlot (Pivk & Le Diberder) por bloco de run e correcao do MC de sinal (bloco splot do config.yaml).

  1. blocos de run: cada amostra de MC com o periodo dela no dado (ou um bloco so, sem RUNNUMBER separando);
  2. em cada bloco: forma do sinal no MC do bloco, fit de massa do dado e sWeights;
  3. w_nLT: nLongTracks do MC levado ao dado sWeighted, por bloco; cada bloco escalado para o N_sig dele;
  4. GBReweighter, alvo = dado sWeighted: Dalitz a partir do MC x w_nLT, depois cinematica + vertice por cima
     -> w_total = w_nLT x w_Dalitz x w_VK (peso do sinal no BDT); aceitancia (cinematica e vertice do B) a partir do
     MC x w_nLT -> w_acc;
  5. fechamento (AUC de um BDT dado x MC) e validacao (dado sWeighted x MC, 6 variaveis por PDF)."""

import datetime
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

from . import config, features, kinematics, massfit, reweighting

SHAPE = ("shift", "scale", "slope")


def _read_file(i, path, tree, names, mass, ranges, decomp):
    import uproot
    with uproot.open(path) as f:
        t = f[tree]
        keys = set(t.keys())
        have = [n for n in names if n in keys]
        parts, offset = [], 0
        if mass in keys:
            for chunk in t.iterate(have, step_size="200 MB", library="np",
                                   decompression_executor=decomp, interpretation_executor=decomp):
                mm = chunk[mass]
                sel = np.zeros(len(mm), dtype=bool)
                for lo, hi in ranges:
                    sel |= (mm > lo) & (mm < hi)
                idx = np.nonzero(sel)[0]
                part = {k: v[idx] for k, v in chunk.items()}
                part["_entry"] = offset + idx
                parts.append(part)
                offset += len(mm)
    cols = have + ["_entry"]
    df = pd.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in cols}) if parts else pd.DataFrame({k: [] for k in cols})
    df["_file"] = i
    return df, {n for n in names if n not in keys}


def read(files, tree, names, mass, ranges, pool, decomp):
    res = list(pool.map(lambda a: _read_file(a[0], a[1], tree, names, mass, ranges, decomp), enumerate(files)))
    return pd.concat([r[0] for r in res], ignore_index=True), sorted(set().union(*[r[1] for r in res]))


def one_per_event(df, run, event, seed):
    perm = np.random.default_rng(seed).permutation(len(df))
    dup = pd.DataFrame({"r": df[run].to_numpy()[perm], "e": df[event].to_numpy()[perm]}).duplicated()
    return df.iloc[np.sort(perm[~dup.to_numpy()])].reset_index(drop=True)


def polarity(name):
    n = os.path.basename(name).lower()
    return "MagDown" if "magdown" in n else "MagUp" if "magup" in n else None


def find_periods(data_files, tree, run, pool, decomp, min_fraction):
    import uproot

    def runs_of(path):
        with uproot.open(path) as f:
            arr = f[tree][run].array(library="np", decompression_executor=decomp, interpretation_executor=decomp)
        u, n = np.unique(arr, return_counts=True)
        return pd.DataFrame({"run": u, "candidates": n, "polarity": polarity(path)})
    files = [f for f in data_files if polarity(f)]
    if not files:
        return None
    runs = pd.concat(list(pool.map(runs_of, files))).groupby(["run", "polarity"], as_index=False)["candidates"].sum()
    runs = runs.sort_values("run")
    both = runs.loc[runs["run"].duplicated(keep=False), "run"].unique()
    if len(both):
        raise ValueError(f"runs nos dois arquivos de polaridade: {both[:10]}")
    seg = (runs["polarity"] != runs["polarity"].shift()).cumsum()
    periods = runs.groupby(seg).agg(polarity=("polarity", "first"), first_run=("run", "min"), last_run=("run", "max"),
                                    n_runs=("run", "size"), candidates=("candidates", "sum")).reset_index(drop=True)
    periods["fraction"] = periods["candidates"] / periods["candidates"].sum()
    periods["ignored"] = periods["fraction"] < float(min_fraction)
    return periods


def propose_blocks(periods, mc_order):
    if periods is None:
        return None
    main = periods[~periods["ignored"]]
    if list(main["polarity"]) != [polarity(s) for s in mc_order]:
        return None
    return {s: {"runs": [int(p.first_run), int(p.last_run)], "mc": [s]} for s, p in zip(mc_order, main.itertuples())}


def gap_blocks(data_files, tree, run, pool, decomp, mc_order):
    """Um bloco por amostra de MC: para cada polaridade, as amostras dela (na ordem de mc_period_order) dividem os runs
    do dado da mesma polaridade nos maiores buracos de RUNNUMBER."""
    import uproot

    def runs_of(path):
        with uproot.open(path) as f:
            return polarity(path), np.unique(f[tree][run].array(library="np", decompression_executor=decomp,
                                                                  interpretation_executor=decomp))
    by_pol = {}
    for pol, r in pool.map(runs_of, [f for f in data_files if polarity(f)]):
        by_pol[pol] = np.union1d(by_pol.get(pol, np.array([], dtype=r.dtype)), r)
    out = {}
    for pol, r in by_pol.items():
        mine = [s for s in mc_order if polarity(s) == pol]
        if not mine or not len(r):
            continue
        gaps = np.argsort(np.diff(r))[::-1][:len(mine) - 1]
        edges = [0] + sorted(int(g) + 1 for g in gaps) + [len(r)]
        for s, a, b in zip(mine, edges[:-1], edges[1:]):
            out[s] = {"runs": [int(r[a]), int(r[b - 1])], "mc": [s]}
    return out or None


def sample_tag(path):
    st = config.stem(path)
    return st.split("__", 1)[1] if "__" in st else st


def run_span(df, run):
    r = df[run].to_numpy()
    return f"{r.min()}-{r.max()} ({len(np.unique(r))} runs)" if len(r) else "empty"


def signal_pdf(x, p, lo, hi, shift=0.0, scale=1.0, parts=False):
    """Gauss + CB (cauda esquerda) + CB (cauda direita), media comum, normalizada em [lo, hi]."""
    mu = p["m0"] + shift
    sg, s1, s2 = p["sigG"] * scale, p["sig1"] * scale, p["sig2"] * scale
    g = massfit.gauss(x, mu, sg) / massfit._norm(massfit.gauss, lo, hi, mu, sg)
    c1 = massfit.crystal_ball(x, mu, s1, p["a1"], p["n1"]) / massfit._norm(massfit.crystal_ball, lo, hi, mu, s1, p["a1"], p["n1"])
    c2 = massfit.crystal_ball(x, mu, s2, p["a2"], p["n2"]) / massfit._norm(massfit.crystal_ball, lo, hi, mu, s2, p["a2"], p["n2"])
    comps = {"Gauss": p["fG"] * g, "CB left tail": (1 - p["fG"]) * p["fCB"] * c1,
             "CB right tail": (1 - p["fG"]) * (1 - p["fCB"]) * c2}
    tot = sum(comps.values())
    return (tot, comps) if parts else tot


def sigma_eff(p, scale=1.0):
    return scale * np.sqrt(p["fG"] * p["sigG"] ** 2 + (1 - p["fG"]) * (p["fCB"] * p["sig1"] ** 2 + (1 - p["fCB"]) * p["sig2"] ** 2))


def fit_points(m, lo, hi, n_bins):
    if not n_bins:
        return m, np.ones(len(m))
    edges = np.linspace(lo, hi, int(n_bins) + 1)
    return 0.5 * (edges[1:] + edges[:-1]), np.histogram(m, edges)[0].astype(float)


def binned_chi2(x, density, n_par, lo, hi, nbins, n_total=None):
    edges = np.linspace(lo, hi, nbins + 1)
    counts = np.histogram(x, edges)[0].astype(float)
    sub = edges[:-1, None] + (np.arange(9) + 0.5)[None, :] / 9 * np.diff(edges)[:, None]
    exp = (len(x) if n_total is None else n_total) * np.diff(edges) * density(sub.ravel()).reshape(sub.shape).mean(1)
    ok = exp >= 5
    chi2, ndf = float(((counts - exp)[ok] ** 2 / exp[ok]).sum()), int(ok.sum()) - n_par
    return chi2, ndf, edges, counts, exp


def minimize(mi, ncall, n_retries):
    mi.migrad(ncall=ncall)
    if not mi.valid:
        mi.hesse()
        mi.migrad(ncall=ncall)
    if not mi.valid:
        mi.strategy = 2
        mi.migrad(ncall=ncall)
    for _ in range(int(n_retries)):
        if mi.valid:
            break
        mi.simplex(ncall=ncall)
        mi.migrad(ncall=ncall)
    return mi


def edm_only(mi, max_edm):
    fm = mi.fmin
    return (fm is not None and not fm.is_valid and max_edm is not None and fm.is_above_max_edm
            and fm.edm < float(max_edm) and not fm.has_reached_call_limit and not fm.hesse_failed)


def converged(mi, max_edm):
    """MIGRAD chegou ao minimo (edm abaixo do objetivo ou de max_edm, sem estourar as chamadas), mesmo com o Hesse
    ruim nos parametros de forma (os sWeights usam so o refit dos rendimentos)."""
    fm = mi.fmin
    if fm is None:
        return False
    if fm.is_valid:
        return True
    goal = max(float(fm.edm_goal), float(max_edm or 0.0))
    return fm.edm < goal and not fm.has_reached_call_limit


def fit_issues(mi, bounds):
    fm = mi.fmin
    if fm is None:
        return ["sem minimizacao"]
    out = []
    if fm.is_above_max_edm:
        out.append(f"EDM {fm.edm:.2g} acima do objetivo {fm.edm_goal:.2g}")
    if fm.has_reached_call_limit:
        out.append("limite de chamadas atingido")
    if fm.hesse_failed:
        out.append("Hesse falhou")
    elif fm.has_made_posdef_covar:
        out.append("covariancia forcada a positiva definida")
    at = [k for k in bounds if k in mi.parameters
          and min(abs(mi.values[k] - bounds[k][1]), abs(bounds[k][2] - mi.values[k])) < 1e-3 * (bounds[k][2] - bounds[k][1])]
    if at:
        out.append("no limite: " + ", ".join(at))
    if not out and not fm.is_valid:
        out.append("status invalido do Minuit")
    return out


def fit_signal_mc(m_mc, lo, hi, bounds, n_bins, n_retries=3):
    from iminuit import Minuit
    pars = tuple(bounds)
    x, n = fit_points(m_mc, lo, hi, n_bins)
    nll = lambda *v: -np.sum(n * np.log(np.clip(signal_pdf(x, dict(zip(pars, v)), lo, hi), 1e-300, None)))
    mi = Minuit(nll, *[bounds[k][0] for k in pars], name=pars)
    mi.errordef = Minuit.LIKELIHOOD
    for k in pars:
        mi.limits[k] = tuple(bounds[k][1:])
    minimize(mi, 30000, n_retries)
    mi.hesse()
    return mi, {k: float(mi.values[k]) for k in pars}


def fit_crossfeeds(cfg, ch):
    """CB + CB no MC de cada cross-feed (intervalo e chute em channels.<CH>.crossfeeds, limites em splot.crossfeed_fit)."""
    import uproot
    fcfg = cfg["splot"]["crossfeed_fit"]
    mass = config.branch(cfg, "mass", ch.name)
    out = []
    for src, spec in ch.crossfeeds.items():
        with uproot.open(spec["file"]) as f:
            mx = f[spec.get("tree", ch.tree)][mass].array(library="np").astype(float)
        xlo, xhi = (float(v) for v in spec["range_mev"])
        mx = mx[(mx > xlo) & (mx < xhi)]
        item = {"src": src, "file": spec["file"], "m": mx, "range": (xlo, xhi), "valid": False, "result": None}
        if mx.size >= int(fcfg.get("min_events", 50)):
            guess = spec.get("mass_guess_mev", "auto")
            guess = float(np.median(mx)) if guess == "auto" else float(guess)
            r = massfit.fit_double_cb(mx, xlo, xhi, guess, fcfg["bounds"], n_retries=int(fcfg.get("n_retries", 6)))
            item.update(result=r, valid=bool(r["valid"]))
        out.append(item)
    return out


def model_options(cfg, ch, sig):
    """(opcoes do modelo do canal, limites {parametro: [chute, min, max]} em MeV)."""
    bounds = {k: [None if v[0] is None else float(v[0]), *sorted((float(v[1]), float(v[2])))]
              for k, v in cfg["splot"]["option_bounds"].items()}
    for key, sk in (("alpha1", "a1"), ("alpha2", "a2"), ("n1", "n1"), ("n2", "n2")):
        b = bounds[key]
        pad = 1e-3 * (b[2] - b[1])
        b[0] = min(max(float(sig[sk]), b[1] + pad), b[2] - pad)
    return dict(ch.model.get("options") or {}), bounds


class Model:
    def __init__(self, sig, peaks, lo, hi, bounds, n_bins, options=None, m_b=5279.34):
        self.sig, self.peaks, self.lo, self.hi, self.bounds, self.n_bins = sig, peaks, lo, hi, bounds, n_bins
        self.options, self.m_b = dict(options or {}), float(m_b)
        self.species = ["sig", "comb"] + [n for n, _ in peaks]
        o = self.options
        names = list(SHAPE)
        names += ["alpha1", "alpha2"] if o.get("free_tails") else []
        names += ["n1", "n2"] if o.get("free_n") else []
        names += ["k1", "k2"] if o.get("free_widths") else []
        names += ["slope2", "f_exp"] if o.get("comb") == "exp2" else []
        if peaks:
            if o.get("peak_shift") == "each":
                names += [f"peak_shift_{n}" for n, _ in peaks]
            elif o.get("peak_shift"):
                names.append("peak_shift")
            names += ["peak_scale"] if o.get("peak_scale") else []
            names += ["peak_stretch"] if o.get("peak_stretch") else []
        self.shape_names = names
        self.param_bounds = {n: list(bounds[n] if n in bounds else bounds["peak_shift"]) for n in names}

    def signal_params(self, sh):
        p = dict(self.sig)
        for key, sk in (("alpha1", "a1"), ("alpha2", "a2"), ("n1", "n1"), ("n2", "n2")):
            if key in sh:
                p[sk] = sh[key]
        p["sig1"] *= sh.get("k1", 1.0)
        p["sig2"] *= sh.get("k2", 1.0)
        return p

    def peak_params(self, name, p, sh):
        q = dict(p)
        d = sh.get(f"peak_shift_{name}", sh.get("peak_shift", 0.0))
        q["mu"] = self.m_b + sh.get("peak_stretch", 1.0) * (p["mu"] - self.m_b) + d
        q["sigma1"] *= sh.get("peak_scale", 1.0)
        q["sigma2"] *= sh.get("peak_scale", 1.0)
        return q

    def comb(self, x, sh):
        c = massfit.exponential_pdf(x, self.lo, self.hi, sh["slope"])
        if "slope2" in sh:
            c = sh["f_exp"] * c + (1.0 - sh["f_exp"]) * massfit.exponential_pdf(x, self.lo, self.hi, sh["slope2"])
        return c

    def shapes(self, x, sh):
        rows = [signal_pdf(x, self.signal_params(sh), self.lo, self.hi, sh["shift"], sh["scale"]), self.comb(x, sh)]
        rows += [massfit.double_cb_pdf(x, self.lo, self.hi, *[q[k] for k in massfit.DOUBLE_CB_PARS])
                 for q in (self.peak_params(n, p, sh) for n, p in self.peaks)]
        return np.vstack(rows)

    def fit(self, m, start, ncall=60000, n_retries=3):
        from iminuit import Minuit
        names = list(self.shape_names) + [f"N_{s}" for s in self.species]
        x, cnt = fit_points(m, self.lo, self.hi, self.n_bins)
        n_sh = len(self.shape_names)

        def nll(*v):
            N = np.asarray(v[n_sh:])
            return N.sum() - np.sum(cnt * np.log(np.clip(N @ self.shapes(x, dict(zip(self.shape_names, v[:n_sh]))),
                                                         1e-300, None)))
        mi = Minuit(nll, *[start[n] for n in names], name=names)
        mi.errordef = Minuit.LIKELIHOOD
        for p in self.shape_names:
            mi.limits[p] = tuple(self.param_bounds[p][1:])
        for s in self.species:
            mi.limits[f"N_{s}"] = (0, 2 * len(m))
        minimize(mi, ncall, n_retries)
        if mi.valid:
            mi.hesse()
        return mi

    def fit_yields(self, x, shape, n_start, n_retries=3):
        from iminuit import Minuit
        P = self.shapes(x, shape)
        names = [f"N_{s}" for s in self.species]
        nll = lambda *N: np.sum(N) - np.sum(np.log(np.clip(np.asarray(N) @ P, 1e-300, None)))
        mi = Minuit(nll, *[max(n_start[s], 1.0) for s in self.species], name=names)
        mi.errordef = Minuit.LIKELIHOOD
        for n in names:
            mi.limits[n] = (0, 2 * len(x))
        minimize(mi, 20000, n_retries)
        mi.hesse()
        return mi, P


def fit_data(m, sig, peaks, lo, hi, bounds, n_bins, min_xf_yield, n_retries=3, options=None, m_b=5279.34):
    peaks, dropped = list(peaks), []
    while True:
        model = Model(sig, peaks, lo, hi, bounds, n_bins, options, m_b)
        nsig0 = max(0.8 * (np.abs(m - sig["m0"]) < 40).sum(), 0.05 * len(m))
        start = {p: model.param_bounds[p][0] for p in model.shape_names} | {"N_sig": nsig0, "N_comb": max(len(m) - nsig0, 1.0)}
        start |= {f"N_{n}": 0.02 * len(m) for n, _ in peaks}
        mi = model.fit(m, start, n_retries=n_retries)
        small = [n for n, _ in peaks if mi.values[f"N_{n}"] < min_xf_yield]
        if not small:
            return model, mi, dropped
        dropped += small
        peaks = [p for p in peaks if p[0] not in small]


def data_bounds(cfg, ch, sig):
    """Limites do fit do dado: splot.data_fit e as opcoes do modelo do canal."""
    options, opt_bounds = model_options(cfg, ch, sig)
    return options, {**opt_bounds, **cfg["splot"]["data_fit"]}


def compute_sweights(P, N):
    A = P / (N @ P)
    V = np.linalg.inv(A @ A.T)
    return V @ A, V


def hist(x, w, e):
    ok = np.isfinite(x)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    h, v = np.histogram(x[ok], e, weights=w[ok])[0], np.histogram(x[ok], e, weights=w[ok] ** 2)[0]
    return h / h.sum(), np.sqrt(np.clip(v, 0, None)) / h.sum()


def chi2_shapes(a, b):
    var = a[1] ** 2 + b[1] ** 2
    ok = var > 0
    return float(((a[0] - b[0])[ok] ** 2 / var[ok]).sum() / max(ok.sum() - 1, 1))


def _corr(x, y):
    from scipy.stats import kendalltau
    ok = np.isfinite(x)
    if ok.sum() < 10:
        return float("nan"), float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1]), float(kendalltau(x[ok], y[ok])[0])


def crossfeed_independence(xf, mass, tree, compare, lo, hi):
    import uproot
    out = {}
    for it in xf:
        with uproot.open(it["file"]) as f:
            t = f[tree]
            keys = set(t.keys())
            items = [(b, how) for b, _, how in compare if b in keys]
            if not items:
                continue
            arr = t.arrays([mass] + [b for b, _ in items], library="np")
        m = arr[mass].astype(float)
        sel = (m > lo) & (m < hi)
        if sel.sum() < 10:
            continue
        out[it["src"]] = {"n": int(sel.sum()), "variables": {
            b: dict(zip(("rho", "tau"), _corr(features.transform(arr[b][sel], how), m[sel]))) for b, how in items}}
    return out


def write_root(path, columns, tree="DecayTree"):
    import uproot
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with uproot.recreate(tmp) as f:
        f.mktree(tree, {k: np.asarray(v).dtype for k, v in columns.items()})
        f[tree].extend({k: np.asarray(v) for k, v in columns.items()})
    os.replace(tmp, path)


def _full_columns(path, tree, names, decomp):
    import uproot
    with uproot.open(path) as f:
        t = f[tree]
        return t.arrays([n for n in names if n in t.keys()], library="np",
                        decompression_executor=decomp, interpretation_executor=decomp), t.num_entries


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    return x


def _validation_names(cfg, groups, feats, dp_axes):
    out = []
    for g in groups or []:
        out += list(feats) if g == "mva" else (["DP_S12"] + list(dp_axes) + ["SQDP_MPRIME", "SQDP_THETA"]) if g == "dalitz" \
            else list(g)
    return list(dict.fromkeys(out))


def _block_label(name, spec):
    runs = spec.get("runs")
    pol = polarity(name) or ""
    return f"{pol} {name.split('_', 1)[1].replace('_', '-') if '_' in name else name} (runs {runs[0]}-{runs[1]})".strip() \
        if runs else "all runs"


def run(cfg, channel, make_plots=None, log=print):
    from . import dalitz

    t_start = time.time()
    scfg = cfg["splot"]
    rcfg = scfg.get("reweighter") or {}
    if make_plots is None:
        make_plots = config.switches(cfg)["splot_plots"]
    ch = config.Channel(channel, cfg)
    CH = ch.name
    out = config.outputs(cfg, CH)["splot"]
    results_dir = config.out_dir(cfg, CH, "splot")
    data_files, mc_files = ch.data_files, ch.mc_files
    sweights_out, mc_weights_out = out[:len(data_files)], out[len(data_files):len(data_files) + len(mc_files)]
    mass, run_b, event_b = (config.branch(cfg, k, CH) for k in ("mass", "run", "event"))
    nlt_b = scfg.get("multiplicity_branch", "nLongTracks")
    lo, hi = ch.fit_range
    slo, shi = ch.sideband
    seed, n_bins_fit, nbins_plot = int(cfg.get("seed", 42)), int(scfg.get("fit_bins") or 0), int(scfg.get("n_bins_plot", 90))
    n_threads = int(cfg.get("n_threads") or os.cpu_count() or 4)
    missing = [p for p in data_files + mc_files + [x["file"] for x in ch.crossfeeds.values()] if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"sPlot {CH}: arquivos nao encontrados:\n  " + "\n  ".join(missing))
    pool, decomp = ThreadPoolExecutor(n_threads), ThreadPoolExecutor(n_threads)
    tm = {}
    try:
        t0 = time.time()
        periods = find_periods(data_files, ch.tree, run_b, pool, decomp, scfg.get("min_period_fraction", 0.005))
        blocks = dict(scfg.get("blocks") or {})
        proposed = propose_blocks(periods, scfg.get("mc_period_order") or []) or gap_blocks(
            data_files, ch.tree, run_b, pool, decomp, scfg.get("mc_period_order") or [])
        if not blocks and scfg.get("auto_blocks", True) and proposed:
            blocks = proposed
        use = list(scfg.get("use_blocks") or []) or list(blocks)
        unknown = [b for b in use if b not in blocks]
        if unknown:
            raise ValueError(f"sPlot {CH}: use_blocks {unknown} nao definidos (blocos: {sorted(blocks)})")
        if not use:
            blocks = {"all": {"runs": None, "mc": [sample_tag(f) for f in mc_files]}}
            use = ["all"]
        mc_sel = [f for f in mc_files if sample_tag(f) in {s for b in use for s in blocks[b]["mc"]}]
        if not mc_sel:
            raise ValueError(f"sPlot {CH}: nenhum arquivo de MC nos blocos {use}")
        if periods is not None:
            log(f"[SPLOT {CH}] periodos do dado:\n" + periods.to_string(index=False))

        feats = config.feature_names(cfg)
        win = float((cfg.get("threshold") or {}).get("dalitz_mass_window_mev", 50.0))
        axes_of, dz_labels, _ = dalitz.axes(cfg, ch, win)
        dp_axes = list(axes_of["dalitz"])
        rw_vars = {"DP": list(dict.fromkeys((rcfg.get("dalitz") or {}).get("vars")
                                            or (["SQDP_MPRIME", "SQDP_THETA"] + dp_axes))),
                   "KV": list(dict.fromkeys(list((rcfg.get("kinematics_vertex") or {}).get("vars") or [])
                                            + (feats if (rcfg.get("kinematics_vertex") or {}).get("with_mva_features", True)
                                               else []))),
                   "ACC": list(dict.fromkeys((rcfg.get("acceptance") or {}).get("vars") or []))}
        compare = {c[0]: (c[1], c[2]) for c in scfg.get("compare") or []}
        val_names = _validation_names(cfg, scfg.get("validation_groups"), feats, dp_axes)
        derived = {"DP_S12", "DP_S13", "DP_S23", "DP_SLOW", "DP_SHIGH", "SQDP_MPRIME", "SQDP_THETA"}
        need = [n for n in dict.fromkeys(val_names + sum(rw_vars.values(), [])) if n not in derived]
        mom = kinematics.momentum_branches(cfg, CH)
        # variavel com mva.features.<v>.branch: lida dessa branch e renomeada para o nome do modelo
        fmap, cfg_f = config.feature_reading(cfg)
        raw = features.raw_branches(cfg_f, need)
        names = list(dict.fromkeys([mass, run_b, event_b, nlt_b] + mom + [fmap.get(n, n) for n in raw]))
        back = {fmap[n]: n for n in raw if n in fmap}
        data, miss_d = read(data_files, ch.tree, names, mass, [(lo, hi), (slo, shi)], pool, decomp)
        mc, miss_m = read(mc_sel, ch.tree, names, mass, [(lo, hi)], pool, decomp)
        data, mc = data.rename(columns=back), mc.rename(columns=back)
        miss_d, miss_m = [back.get(n, n) for n in miss_d], [back.get(n, n) for n in miss_m]
        hard = [c for c in [mass, run_b, event_b, nlt_b] + mom if c in miss_d or c in miss_m]
        if hard:
            raise KeyError(f"sPlot {CH}: branches obrigatorias ausentes: {hard}")
        missing_br = set(miss_d) | set(miss_m)
        skipped = [n for n in need if set(features.raw_branches(cfg_f, [n])) & missing_br]
        if skipped:
            log(f"[SPLOT {CH}] AVISO: sem branch nas ntuplas (ficam fora): {skipped}")
        val_names = [n for n in val_names if n not in skipped]
        rw_vars = {k: [n for n in v if n not in skipped] for k, v in rw_vars.items()}
        n_read = (len(data), len(mc))
        if scfg.get("drop_multiple_candidates", True):
            data, mc = one_per_event(data, run_b, event_b, seed), one_per_event(mc, run_b, event_b, seed)
        n_unique = (len(data), len(mc))
        runs_read = run_span(data, run_b)
        data["_block"] = ""
        for b in use:
            if blocks[b]["runs"] is None:
                data["_block"] = b
            else:
                data.loc[data[run_b].between(*blocks[b]["runs"]).to_numpy(), "_block"] = b
        data = data[data["_block"] != ""]
        mc["_block"] = ""
        tag_of = [sample_tag(f) for f in mc_sel]
        for b in use:
            sel = np.isin(np.array([tag_of[i] for i in mc["_file"]], dtype=object), blocks[b]["mc"])
            mc.loc[sel, "_block"] = b
        m_all = data[mass].to_numpy(float)
        d = data[(m_all > lo) & (m_all < hi)].reset_index(drop=True)
        sb = data[(m_all > slo) & (m_all < shi)].reset_index(drop=True)
        mcf = mc[mc["_block"] != ""].reset_index(drop=True)
        del data, mc
        for df in (d, sb, mcf):
            features.add(cfg_f, df, [n for n in need if n not in skipped and n in (cfg_f.get("engineered") or {})])
        for df in (d, mcf):
            for k, v in dalitz.variables(df, cfg, ch).items():
                df[k] = v
        m, m_sb = d[mass].to_numpy(float), sb[mass].to_numpy(float)
        log(f"[SPLOT {CH}] {lo:.0f}-{hi:.0f} MeV (dado, MC): lidos {n_read}, 1 por evento {n_unique}, "
            f"usados ({len(d)}, {len(mcf)}) em {len(use)} bloco(s); sideband {slo:.0f}-{shi:.0f} MeV: {len(sb)}")
        tm["leitura"] = time.time() - t0

        t0 = time.time()
        n_retries = int(scfg.get("fit_retries", 3))
        xf = fit_crossfeeds(cfg, ch)
        peaks = [(f"xf_{it['src']}", it["result"]["values"]) for it in xf if it["valid"]] if scfg.get("use_crossfeeds", True) else []
        max_edm = scfg.get("max_edm_accept")
        d_blk, m_blk = d["_block"].to_numpy(), mcf["_block"].to_numpy()
        fits, species = {}, []
        sw_all = {}
        for b in use:
            sd, sm = d_blk == b, m_blk == b
            m_b, m_mc = m[sd], mcf[mass].to_numpy(float)[sm]
            mi_mc, sig = fit_signal_mc(m_mc, lo, hi, scfg["signal_mc"], n_bins_fit, n_retries)
            chi_mc = binned_chi2(m_mc, lambda x: signal_pdf(x, sig, lo, hi), len(sig), lo, hi, nbins_plot)
            options, bounds = data_bounds(cfg, ch, sig)
            model, mi, dropped = fit_data(m_b, sig, peaks, lo, hi, bounds, n_bins_fit,
                                          float(scfg.get("min_crossfeed_yield", 5.0)), n_retries, options=options,
                                          m_b=cfg["b_mass_mev"])
            if edm_only(mi, max_edm):
                mi.hesse()
            shape = {p: float(mi.values[p]) for p in model.shape_names}
            pb = model.param_bounds
            at_limit = [p for p in model.shape_names if min(abs(shape[p] - pb[p][1]), abs(pb[p][2] - shape[p]))
                        < 1e-3 * (pb[p][2] - pb[p][1])]
            Nfit = np.array([mi.values[f"N_{s}"] for s in model.species])
            chi_d = binned_chi2(m_b, lambda x: Nfit @ model.shapes(x, shape) / Nfit.sum(),
                                len(model.shape_names) + len(model.species), lo, hi, nbins_plot)
            my, P = model.fit_yields(m_b, shape, {s: mi.values[f"N_{s}"] for s in model.species}, n_retries)
            N = np.array([my.values[f"N_{s}"] for s in model.species])
            N_err = np.array([my.errors[f"N_{s}"] for s in model.species])
            sw, V = compute_sweights(P, N)
            del P
            dev_sum, dev_evt = float(np.abs(sw.sum(1) / N - 1).max()), float(np.abs(sw.sum(0) - 1).max())
            data_issues = fit_issues(mi, model.param_bounds) + [f"refit dos rendimentos: {s}" for s in fit_issues(my, {})]
            problems = []
            if not mi_mc.valid and scfg.get("require_valid_signal_mc", False):
                problems.append(f"fit do MC de sinal invalido ({'; '.join(fit_issues(mi_mc, scfg['signal_mc']))})")
            data_ok = converged(mi, max_edm) and (my.valid or edm_only(my, max_edm))
            if data_ok and not mi.valid:
                log(f"[SPLOT {CH} {b}] AVISO: fit de massa convergiu (edm {mi.fmin.edm:.2g}) mas o Minuit diz invalido "
                    f"({'; '.join(data_issues)}) -- aceito, os sWeights usam o refit dos rendimentos")
            if not data_ok:
                problems.append(f"fit do dado ou refit dos rendimentos invalido ({'; '.join(data_issues)})")
            if dev_sum > 1e-3 or dev_evt > 1e-4:
                problems.append(f"somas dos sWeights erradas ({dev_sum:.2e}, {dev_evt:.2e})")
            if scfg.get("max_chi2_ndf") is not None and chi_d[0] / chi_d[1] > float(scfg["max_chi2_ndf"]):
                problems.append(f"chi2/ndf do fit de massa {chi_d[0] / chi_d[1]:.2f} > max_chi2_ndf")
            if problems:
                raise RuntimeError(f"sPlot {CH} bloco {b} invalido (nada gravado): " + "; ".join(problems))
            for k, s in enumerate(model.species):
                sw_all.setdefault(s, np.zeros(len(d)))[sd] = sw[k]
                if s not in species:
                    species.append(s)
            mu_d = sig["m0"] + shape["shift"]
            half = float(scfg.get("window_nsigma", 2.0)) * sigma_eff(model.signal_params(shape), shape["scale"])
            dens_w = N[:, None] * model.shapes(np.linspace(mu_d - half, mu_d + half, 2001), shape)
            fits[b] = {"r": {"CH": CH, "decay": ch.decay, "xlabel": ch.mass_label + r" [MeV/$c^2$]", "lo": lo, "hi": hi,
                             "n_mc": len(m_mc), "sig_valid": bool(mi_mc.valid), "V": V, "sig": sig, "model": model,
                             "shape": shape, "Nfit": Nfit, "N": N, "N_err": N_err, "chi_mc": chi_mc, "chi_d": chi_d,
                             "xf": xf, "block_label": _block_label(b, blocks[b])},
                       "summary": {"runs": blocks[b]["runs"], "mc": blocks[b]["mc"], "n_data": int(sd.sum()),
                                   "n_mc": int(sm.sum()),
                                   "signal_mc": {"values": sig, "errors": {k: float(mi_mc.errors[k]) for k in sig},
                                                 "valid": bool(mi_mc.valid), "chi2_ndf": chi_mc[0] / chi_mc[1]},
                                   "species": model.species, "yields": dict(zip(model.species, N)),
                                   "errors": dict(zip(model.species, N_err)), "shape": shape,
                                   "shape_errors": {p: float(mi.errors[p]) for p in model.shape_names},
                                   "shape_at_limit": at_limit, "model_options": model.options, "bounds": bounds,
                                   "crossfeeds_dropped": dropped, "chi2_ndf": chi_d[0] / chi_d[1], "valid": bool(data_ok),
                                   "edm": float(mi.fmin.edm), "minuit_issues": data_issues,
                                   "sweight_checks": {"max_rel_dev_sum_w": dev_sum, "max_dev_sum_species": dev_evt},
                                   "window_purity": float(dens_w[0].sum() / dens_w.sum())}}
            log(f"[SPLOT {CH} {b}] N_sig = {N[0]:.0f} +- {N_err[0]:.0f}, chi2/ndf = {chi_d[0] / chi_d[1]:.2f}, "
                f"no limite: {at_limit}")
        w_d = sw_all["sig"]
        tm["fits + sWeights"] = time.time() - t0

        t0 = time.time()
        m_mc_all = mcf[mass].to_numpy(float)
        compare_items = [(n, compare.get(n, (n, None))[1]) for n in val_names
                         if n not in derived and n in mcf]

        def indep_one(item):
            b, how = item
            rho, tau = _corr(features.transform(mcf[b], how), m_mc_all)
            res = {"rho_signal_mc": rho, "tau_signal_mc": tau}
            if b in sb:
                rho_c, tau_c = _corr(features.transform(sb[b], how), m_sb)
                res |= {"rho_sideband": rho_c, "tau_sideband": tau_c}
            return b, res
        indep = dict(pool.map(indep_one, compare_items))
        indep_xf = crossfeed_independence(xf, mass, ch.tree, [(b, None, how) for b, how in compare_items], lo, hi)
        tm["independencia"] = time.time() - t0

        t0 = time.time()
        n_nlt = int(scfg.get("nlt_bins", 15))
        n_sig_tot = sum(float(F["r"]["N"][0]) for F in fits.values())
        w_pid = np.zeros(len(mcf))
        nlt, nlt_diag = {}, []
        for b, F in fits.items():
            sd, sm = d_blk == b, m_blk == b
            w_nlt, edges, ratio = reweighting.nlt_weights(d[nlt_b].to_numpy(float)[sd], w_d[sd],
                                                          mcf[nlt_b].to_numpy(float)[sm], n_nlt)
            nlt[b] = (edges, ratio)
            w_pid[sm] = w_nlt * (float(F["r"]["N"][0]) / n_sig_tot) * len(mcf) / int(sm.sum())
            nlt_diag.append({"block": b, "bins": len(ratio), "min": float(w_nlt.min()), "max": float(w_nlt.max()),
                             "n_eff": reweighting.n_eff(w_nlt)})
        n_folds, n_max, w_max = int(rcfg.get("folds", 3)), int(rcfg.get("n_max", 200000)), float(rcfg.get("w_max", 5.0))
        params = {"DP": (rcfg.get("dalitz") or {}).get("params") or {},
                  "KV": (rcfg.get("kinematics_vertex") or {}).get("params") or {},
                  "ACC": (rcfg.get("acceptance") or {}).get("params") or {}}
        rw_diag = {}

        def run_rw(k, w0):
            if not rw_vars[k]:
                return w0.copy()
            log(f"[SPLOT {CH}] reweighter {k}: {rw_vars[k]}")
            w1 = reweighting.reweight(params[k], reweighting.matrix(mcf, rw_vars[k]), w0,
                                      reweighting.matrix(d, rw_vars[k]), w_d, n_folds=n_folds, n_max=n_max, w_max=w_max,
                                      threads=n_threads, seed=seed, log=log)
            rw_diag[k] = {"vars": rw_vars[k], "params": params[k], "multiplier": reweighting.multiplier_summary(w0, w1, w_max),
                          "n_eff_before": reweighting.n_eff(w0), "n_eff_after": reweighting.n_eff(w1)}
            return w1
        w_dp = run_rw("DP", w_pid)
        w_final = run_rw("KV", w_dp)
        w_acc = run_rw("ACC", w_pid)
        f_dp = np.divide(w_dp, w_pid, out=np.ones_like(w_dp), where=w_pid > 0)
        f_vk = np.divide(w_final, w_dp, out=np.ones_like(w_final), where=w_dp > 0)
        w_vk = w_pid * f_vk
        w_vk *= w_pid.sum() / w_vk.sum()
        tm["correcao do MC"] = time.time() - t0

        t0 = time.time()
        clo = int(rcfg.get("closure_n_max", 200000))
        cl_vars = {"MVA": list(dict.fromkeys(rw_vars["KV"] + rw_vars["DP"])), "ACC": rw_vars["ACC"]}
        closure, rocs = {}, {}
        ones = np.ones(len(mcf))
        for k, wk in (("MVA", w_final), ("ACC", w_acc)):
            if not cl_vars[k]:
                continue
            Xm, Xd = reweighting.matrix(mcf, cl_vars[k]), reweighting.matrix(d, cl_vars[k])
            a0 = reweighting.closure_auc(ones, Xm, Xd, w_d, n_max=clo, seed=seed)
            a1 = reweighting.closure_auc(wk, Xm, Xd, w_d, n_max=clo, seed=seed)
            closure[k] = {"vars": cl_vars[k], "auc_uncorrected": a0[0], "auc_corrected": a1[0]}
            if k == "MVA":
                rocs = {"uncorrected": a0, "final": a1}
            log(f"[SPLOT {CH}] fechamento {k}: AUC {a0[0]:.3f} -> {a1[0]:.3f}")
        tm["fechamento"] = time.time() - t0

        from . import validation
        lbl = lambda s: s.replace("@1", ch.track_label(cfg, 1)).replace("@2", ch.track_label(cfg, 2)).replace("@3", ch.track_label(cfg, 3))
        tab_names = list(dict.fromkeys(val_names + sum(rw_vars.values(), [])))
        vd = {n: features.transform(d[n], compare.get(n, (n, None))[1]) for n in tab_names}
        vm = {n: features.transform(mcf[n], compare.get(n, (n, None))[1]) for n in tab_names}
        prange, nbv = scfg.get("plot_range") or {}, int(scfg.get("n_bins_validation", 40))
        edges = {n: validation.edges_of(vd[n], vm[n], prange.get(n), nbv) for n in tab_names}
        stages = {"uncorrected": ones, "w_nlt": w_pid, "w_nlt_vk": w_vk, "w_nlt_dalitz": w_dp, "w_total": w_final,
                  "w_acc": w_acc}
        table = {n: {s: validation.chi2_ndf(validation.hnorm(vd[n], w_d, edges[n]), validation.hnorm(vm[n], w, edges[n]))
                     for s, w in stages.items()} for n in tab_names}

        t0 = time.time()
        fd, ed = d["_file"].to_numpy(), d["_entry"].to_numpy()
        idx = {b: i for i, b in enumerate(use)}
        blk_idx = np.array([idx[b] for b in d_blk], dtype=np.int64)
        for i, (path_in, path_out) in enumerate(zip(data_files, sweights_out)):
            full, n = _full_columns(path_in, ch.tree, [run_b, event_b, mass], decomp)
            rows = fd == i
            cols = {"entry": np.arange(n, dtype=np.int64), run_b: full[run_b], event_b: full[event_b],
                    "in_fit_range": (full[mass] > lo) & (full[mass] < hi), "kept": np.zeros(n, dtype=bool),
                    "block": np.full(n, -1, dtype=np.int64)}
            cols["kept"][ed[rows]] = True
            cols["block"][ed[rows]] = blk_idx[rows]
            for s in species:
                arr = np.zeros(n)
                arr[ed[rows]] = sw_all[s][rows]
                cols[f"sw_{s}"] = arr
            write_root(path_out, cols)
        fm, em = mcf["_file"].to_numpy(), mcf["_entry"].to_numpy()
        sel_index = {path: j for j, path in enumerate(mc_sel)}
        for path_in, path_out in zip(mc_files, mc_weights_out):
            full, n = _full_columns(path_in, ch.tree, [mass], decomp)
            cols = {"entry": np.arange(n, dtype=np.int64), "in_fit_range": (full[mass] > lo) & (full[mass] < hi),
                    "kept": np.zeros(n, dtype=bool)}
            for k in ("w_total", "w_acc", "w_nlt", "w_dalitz", "w_vk"):
                cols[k] = np.zeros(n)
            if path_in in sel_index:
                rows = fm == sel_index[path_in]
                cols["kept"][em[rows]] = True
                for k, v in (("w_total", w_final), ("w_acc", w_acc), ("w_nlt", w_pid), ("w_dalitz", f_dp), ("w_vk", f_vk)):
                    cols[k][em[rows]] = v[rows]
            write_root(path_out, cols)
        tm["gravacao"] = time.time() - t0

        plots, chi2_sdp = {}, {}
        if make_plots:
            t0 = time.time()
            os.makedirs(results_dir, exist_ok=True)
            plots["blocks"] = {b: validation.make_block(F["r"], results_dir, b if len(use) > 1 else "")
                               for b, F in fits.items()}
            plots["fit_crossfeeds"] = validation.make_crossfeeds(next(iter(fits.values()))["r"], results_dir)
            plots["sweights"] = validation.sweights_blocks(os.path.join(results_dir, f"splot_sweights_{CH}.pdf"),
                                                           {b: F["r"] for b, F in fits.items()})
            plots["w_nlt"] = validation.nlt_ratio(os.path.join(results_dir, f"splot_w_nLT_{CH}.pdf"), nlt, ch.decay)
            sq = ["SQDP_MPRIME", "SQDP_THETA"]
            plots["sdp"], chi2_sdp = validation.sdp_reweighter(
                os.path.join(results_dir, f"splot_SDP_reweighter_{CH}.pdf"), mcf[sq].to_numpy(float), d[sq].to_numpy(float),
                w_d, w_pid, w_final, ch.decay, ch.fold, int(scfg.get("sdp_bins", 50)))
            if rocs:
                plots["closure_roc"] = validation.closure_roc(os.path.join(results_dir, f"splot_closure_ROC_{CH}.pdf"),
                                                              rocs, ch.decay)
            labels = {n: dz_labels.get(n) or lbl(compare.get(n, (n, None))[0]) for n in val_names}
            series = [(w_vk, r"MC $\times\, w_{nLT}\, w_{VK}$", validation.C_VK, "--", None, "VK"),
                      (w_final, r"MC $\times\, w_{FINAL}$", validation.C_CORR, "-", "o", "FINAL")]
            plots["validation"] = validation.validation_pages(os.path.join(results_dir, "validation"), CH, ch.decay,
                                                              val_names, vd, vm, w_d, series, edges, labels, set(feats))
            tm["plots"] = time.time() - t0
        flag = float(scfg.get("independence_flag", 0.05))
        summary = {
            "channel": CH, "created": datetime.datetime.now().isoformat(timespec="seconds"), "status": "ok",
            "fit_range_mev": [lo, hi], "sideband_mev": [slo, shi],
            "inputs": {"data": data_files, "mc": mc_files, "mc_used": mc_sel,
                       "crossfeeds": {s: x["file"] for s, x in ch.crossfeeds.items()}},
            "outputs": {"sweights": sweights_out, "mc_weights": mc_weights_out, "plots": plots},
            "periods": None if periods is None else periods.to_dict(orient="records"),
            "blocks": blocks, "use_blocks": use, "data_runs_read": runs_read,
            "candidates": {"read": list(n_read), "one_per_event": list(n_unique), "data_fit": len(m),
                           "data_sideband": len(sb), "mc_fit": len(mcf)},
            "skipped_variables": skipped,
            "crossfeeds": [{"source": it["src"], "file": it["file"], "valid": it["valid"], "n": int(it["m"].size),
                            "values": (it["result"] or {}).get("values")} for it in xf],
            "fits": {b: F["summary"] for b, F in fits.items()},
            "dalitz": {"pair": list(ch.pair), "sq_pair": list(ch.sq[:2]), "theta_folded": ch.fold},
            "mc_correction": {"nlt": nlt_diag, "reweighter": rw_diag,
                              "n_eff": {k: reweighting.n_eff(w) for k, w in stages.items()}, "n_mc": len(mcf)},
            "closure": closure, "chi2_sdp": chi2_sdp,
            "independence": indep, "independence_crossfeed": indep_xf,
            "independence_flagged": sorted(b for b, v in indep.items() if any(abs(x) > flag for x in v.values() if x == x))
                                    + sorted(f"xf_{s}:{b}" for s, rr in indep_xf.items() for b, v in rr["variables"].items()
                                             if any(abs(x) > flag for x in v.values() if x == x)),
            "chi2_ndf_variables": table,
            "timing_s": tm | {"total": time.time() - t_start},
        }
        summary = plain(summary)
        os.makedirs(results_dir, exist_ok=True)
        with open(out[-1], "w") as f:
            yaml.safe_dump(summary, f, sort_keys=False, allow_unicode=True)
        log(f"[SPLOT {CH}] N_sig = {n_sig_tot:.0f} em {len(use)} bloco(s), MC efetivo "
            f"{reweighting.n_eff(w_final):.0f}/{len(mcf)}")
        return summary
    finally:
        pool.shutdown(wait=False)
        decomp.shutdown(wait=False)
