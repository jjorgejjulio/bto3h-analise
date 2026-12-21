"""Modelo de massa do B (MeV) do sPlot, do threshold do MVA e do fit final -- numpy + iminuit, config em
fits/mass_model.yaml.

  sinal         Gauss + CB(cauda esq.) + CB(cauda dir.), media comum; forma do MC de sinal, no dado so mu e um
                fator de largura (scale) flutuam.
  combinatorio  exp (slope) ou exp2 = f_comb * exp(slope) + (1 - f_comb) * exp(slope2): uma exponencial ingreme
                (o fundo parcialmente reconstruido que sobe na borda de baixo) + uma quase plana (o combinatorio
                que sobra em massa alta). Os intervalos de slope e slope2 nao se sobrepoem, entao as duas nao trocam
                de papel.
  peakings      CB + CB do MC de cada cross-feed, forma fixa; so o rendimento flutua.

Fit simples (todas as cargas) e simultaneo B-/B+ (mesma forma nas duas cargas, N e A_raw por especie, com
N(B-) = N (1 + A) / 2 e N(B+) = N (1 - A) / 2)."""

import copy
import os

import numpy as np
import yaml

from utils_selections import channels as chreg
from utils_selections import crossfeed, datasets, masses, massfit

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "mass_model.yaml")
TREE = "DecayTree"
COMB_PARS = {"exp": ("slope",), "exp2": ("slope", "slope2", "f_comb")}
SIGNAL_MC_PARS = ("m0", "sigG", "sig1", "sig2", "a1", "n1", "a2", "n2", "fG", "fCB")
SIGNAL_FREE = ("a1", "a2", "n1", "n2", "sig1", "sig2", "sigG", "fG", "fCB")
WIDTHS = ("sig1", "sig2", "sigG")
PARTS_LABEL = {"all": "", "minus": "-", "plus": "+"}


# ----------------------------------------------------------------------------------------------------- config / io

def load_config(path=None):
    with open(path or CONFIG) as f:
        return yaml.safe_load(f) or {}


def channel_setup(channel, cfg=None):
    """{"channel", "range", "peaks", "comb", "mass_branch"} do canal (fits/mass_model.yaml): intervalo e combinatorio
    = os de channels.<CH> ou, se o canal nao disser, os globais (range_mev, comb)."""
    cfg = cfg or load_config()
    ch = chreg.get(channel).name
    own = (cfg.get("channels") or {}).get(ch)
    if own is None:
        raise ValueError(f"fits/mass_model.yaml: canal {ch} nao esta em channels")
    rng = own.get("range_mev") or cfg.get("range_mev")
    if not rng:
        raise ValueError(f"fits/mass_model.yaml: sem range_mev (nem global nem em channels.{ch})")
    comb = str(own.get("comb") or cfg.get("comb") or "exp")
    if comb not in COMB_PARS:
        raise ValueError(f"fits/mass_model.yaml: comb = {comb!r} ({ch}) -- use {list(COMB_PARS)}")
    tails = list(own.get("float_tails") or [])
    bad = [t for t in tails if t not in SIGNAL_FREE]
    if bad:
        raise ValueError(f"fits/mass_model.yaml: channels.{ch}.float_tails {bad} -- use {list(SIGNAL_FREE)}")
    peak_float = list(own.get("peak_float") or [])
    bad = [t for t in peak_float if t not in ("shift", "shift_each", "stretch", "scale")]
    if bad:
        raise ValueError(f"fits/mass_model.yaml: channels.{ch}.peak_float {bad} -- use shift, shift_each, stretch, scale")
    lo, hi = (float(v) for v in rng)
    dp = {**(cfg.get("data_params") or {}), **(own.get("data_params") or {})}
    return {"channel": ch, "range": (lo, hi), "peaks": chreg.ordered(own.get("peaks") or []), "comb": comb,
            "float_tails": tails, "peak_float": [f"peak_{t}" for t in peak_float], "data_params": dp,
            "mass_branch": masses.channel_mass(ch)}


def peak_files(channel, kind="final", paths_config=None, cfg=None):
    """{origem: arquivo do cross-feed} dos peakings do canal."""
    st = channel_setup(channel, cfg)
    return {src: datasets.crossfeed_sample_path(src, st["channel"], kind, paths_config) for src in st["peaks"]}


def read(files, branches, tree=TREE):
    """{branch: array} de todos os arquivos, na ordem, + "_file" (indice do arquivo) e "_entry" (linha no arquivo)."""
    import uproot
    parts = {b: [] for b in branches}
    fidx, entry = [], []
    for i, path in enumerate(files):
        with uproot.open(path) as f:
            t = f[tree]
            missing = [b for b in branches if b not in t.keys()]
            if missing:
                raise KeyError(f"{path}: branches ausentes {missing}")
            arr = t.arrays(branches, library="np")
        n = len(arr[branches[0]])
        for b in branches:
            parts[b].append(np.asarray(arr[b]))
        fidx.append(np.full(n, i, dtype=np.int64))
        entry.append(np.arange(n, dtype=np.int64))
    out = {b: (np.concatenate(v) if v else np.array([])) for b, v in parts.items()}
    out["_file"] = np.concatenate(fidx) if fidx else np.array([], dtype=np.int64)
    out["_entry"] = np.concatenate(entry) if entry else np.array([], dtype=np.int64)
    return out


def species_latex(channel):
    c = chreg.get(channel)
    # cada particula entre chaves: "\pi" + "K" sem chaves vira o simbolo inexistente "\piK" no mathtext
    return "".join("{" + ((r"\bar{p}" if q < 0 else "p") if s == "P" else chreg.LATEX_SPECIES[s]) + "}"
                   for s, q in zip(c.species, c.charges))


def peak_label(src, dst):
    return rf"${species_latex(src)} \to {species_latex(dst)}$"


def mass_xlabel(channel):
    return chreg.get(channel).mass_label() + r" [MeV/$c^2$]"


def charge_decay(channel, part):
    """Decaimento com a carga do B explicita (part = all/minus/plus)."""
    dec = chreg.get(channel).decay_latex
    if part == "all":
        return dec
    same, opp = ("-", "+") if part == "minus" else ("+", "-")
    return dec.replace(r"\pm", same).replace(r"\mp", opp)


# --------------------------------------------------------------------------------------------------------- shapes

def signal_pdf(x, p, lo, hi, mu=None, scale=1.0):
    """Gauss + CB(cauda esq.) + CB(cauda dir.), media comum, normalizada em [lo, hi]."""
    mu = p["m0"] if mu is None else mu
    sg, s1, s2 = p["sigG"] * scale, p["sig1"] * scale, p["sig2"] * scale
    g = massfit.gauss(x, mu, sg) / massfit._norm(massfit.gauss, lo, hi, mu, sg)
    c1 = massfit.crystal_ball(x, mu, s1, p["a1"], p["n1"]) / massfit._norm(massfit.crystal_ball, lo, hi, mu, s1, p["a1"], p["n1"])
    c2 = massfit.crystal_ball(x, mu, s2, p["a2"], p["n2"]) / massfit._norm(massfit.crystal_ball, lo, hi, mu, s2, p["a2"], p["n2"])
    return p["fG"] * g + (1 - p["fG"]) * (p["fCB"] * c1 + (1 - p["fCB"]) * c2)


def _peak_bound(k):
    return "peak_shift" if k == "peak_shift_each" else k


def sigma_eff(p, scale=1.0):
    return float(scale * np.sqrt(p["fG"] * p["sigG"] ** 2
                                 + (1 - p["fG"]) * (p["fCB"] * p["sig1"] ** 2 + (1 - p["fCB"]) * p["sig2"] ** 2)))


def _points(m, lo, hi, n_bins, w=None):
    """(x, contagem) do fit: centros dos bins nao vazios (n_bins > 0) ou os candidatos com contagem 1 (ou o peso)."""
    m = np.asarray(m, dtype=float)
    sel = (m > lo) & (m < hi)
    m, w = m[sel], (None if w is None else np.asarray(w, dtype=float)[sel])
    if not n_bins:
        return m, (np.ones(len(m)) if w is None else w)
    edges = np.linspace(lo, hi, int(n_bins) + 1)
    n = np.histogram(m, edges, weights=w)[0].astype(float)
    keep = n > 0
    return 0.5 * (edges[1:] + edges[:-1])[keep], n[keep]


def _minimize(mi, ncall=50000, n_retries=3):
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
    mi.hesse()
    return mi


def _at_limit(mi):
    out = []
    for p in mi.parameters:
        lo, hi = mi.limits[p]
        if np.isfinite(lo) and np.isfinite(hi) and min(abs(mi.values[p] - lo), abs(hi - mi.values[p])) < 1e-3 * (hi - lo):
            out.append(p)
    return out


def fit_signal_mc(m, lo, hi, cfg=None, n_bins=None, w=None):
    """Forma do sinal no MC (todos os parametros livres), com o peso w do MC (w_mc do sPlot) se dado.
    -> {"values", "errors", "valid", "n", "n_eff", "chi2_ndf", "weighted"}."""
    from iminuit import Minuit
    cfg = cfg or load_config()
    b = cfg["signal_mc"]
    n_bins = cfg.get("fit_bins", 1000) if n_bins is None else n_bins
    x, n = _points(m, lo, hi, n_bins, w)
    nll = lambda *v: -np.sum(n * np.log(np.clip(signal_pdf(x, dict(zip(SIGNAL_MC_PARS, v)), lo, hi), 1e-300, None)))
    mi = Minuit(nll, *[b[k][0] for k in SIGNAL_MC_PARS], name=SIGNAL_MC_PARS)
    mi.errordef = Minuit.LIKELIHOOD
    for k in SIGNAL_MC_PARS:
        mi.limits[k] = (b[k][1], b[k][2])
    _minimize(mi)
    vals = {k: float(mi.values[k]) for k in SIGNAL_MC_PARS}
    mm = np.asarray(m, float)
    sel = (mm > lo) & (mm < hi)
    mm, ww = mm[sel], (np.ones(int(sel.sum())) if w is None else np.asarray(w, float)[sel])
    n_eff = float(ww.sum() ** 2 / (ww ** 2).sum()) if (ww ** 2).sum() > 0 else 0.0
    chi2, ndf = binned_chi2(mm, lambda t: ww.sum() * signal_pdf(t, vals, lo, hi), lo, hi,
                            int(cfg.get("plot_bins", 100)), len(SIGNAL_MC_PARS), w=None if w is None else ww)[:2]
    return {"values": vals, "errors": {k: float(mi.errors[k]) for k in SIGNAL_MC_PARS}, "valid": bool(mi.valid),
            "at_limit": _at_limit(mi), "n": int(len(mm)), "n_eff": n_eff, "weighted": w is not None,
            "chi2_ndf": chi2 / ndf if ndf > 0 else float("nan"), "sigma_eff_mev": sigma_eff(vals), "range_mev": [lo, hi]}


def fit_peaks(channel, kind="final", paths_config=None, cfg=None, log=print):
    """Forma CB + CB de cada peaking do canal no MC do cross-feed (intervalo e chute: crossfeed.yaml)."""
    st = channel_setup(channel, cfg)
    ch, mass = st["channel"], st["mass_branch"]
    xcfg = crossfeed.load_config()
    out = []
    for src, path in peak_files(ch, kind, paths_config, cfg).items():
        fcfg, per = crossfeed.fit_settings(src, ch, xcfg)
        xlo, xhi = (float(v) for v in per["range_mev"])
        m = read([path], [mass], tree=crossfeed.TREE)[mass].astype(float)
        m = m[(m > xlo) & (m < xhi)]
        if m.size < int(fcfg.get("min_events", 50)):
            log(f"[MASSA {ch}] peaking {src}: so {m.size} eventos do MC em {xlo:.0f}-{xhi:.0f} MeV -- fora do modelo")
            continue
        guess = per.get("mass_guess_mev", "auto")
        guess = float(np.median(m)) if guess == "auto" else float(guess)
        r = massfit.fit_double_cb(m, xlo, xhi, guess, fcfg["bounds"], n_retries=int(fcfg.get("n_retries", 6)))
        out.append({"name": f"xf_{src}", "src": src, "label": peak_label(src, ch), "values": r["values"],
                    "fit": r, "m": m, "range": (xlo, xhi), "file": path})
        log(f"[MASSA {ch}] peaking {src}: {m.size} eventos, mu = {r['values']['mu']:.1f} MeV, "
            f"sigma_eff = {r['sigma_eff_mev']:.1f} MeV, valido = {r['valid']}")
    return out


# ---------------------------------------------------------------------------------------------------------- model

class Model:
    """sinal + combinatorio + peakings no intervalo [lo, hi]; especies = ["sig", "comb", "xf_<SRC>", ...].
    Parametros de forma (self.shape_names) = mu, scale, as caudas livres (float_tails), os do combinatorio
    (COMB_PARS[comb]) e, com peak_float, o deslocamento (peak_shift), a distancia ao m_B (peak_stretch) e o fator de
    largura (peak_scale) comuns aos peakings."""

    def __init__(self, channel, sig, peaks, lo, hi, cfg=None, comb=None, tails=None):
        cfg = cfg or load_config()
        self.channel, self.sig, self.peaks, self.lo, self.hi = chreg.get(channel).name, dict(sig), list(peaks), lo, hi
        setup = channel_setup(self.channel, cfg)
        self.comb = comb or setup["comb"]
        self.tails = tuple(setup["float_tails"] if tails is None else tails)
        self.peak_free = tuple(setup["peak_float"])
        self._set_shape_names()
        self._set_species()
        dp = setup["data_params"]
        w = float(dp.get("mu_window", 25.0))
        self.bounds = {"mu": [sig["m0"], sig["m0"] - w, sig["m0"] + w]}
        for k in ("scale",) + COMB_PARS["exp2"] + tuple(_peak_bound(k) for k in self.peak_free):
            if k not in dp:
                raise ValueError(f"fits/mass_model.yaml: data_params.{k} nao definido")
            self.bounds[k] = [float(v) for v in dp[k]]
        for p in self.peaks:
            self.bounds[f"peak_shift_{p['name']}"] = list(self.bounds.get("peak_shift", [0.0, -25.0, 25.0]))
        b1, b2 = self.bounds["slope"], self.bounds["slope2"]
        self.slope_exp = [b1[0], min(b1[1], b2[1]), max(b1[2], b2[2])]   # exponencial simples: o intervalo todo
        if self.comb == "exp":
            self.bounds["slope"] = list(self.slope_exp)
        lo_f, hi_f = (float(v) for v in dp.get("tail_factor", [0.5, 2.0]))
        lo_w, hi_w = (float(v) for v in dp.get("width_factor", [0.7, 1.6]))
        for k in self.tails:   # parametro do sinal livre no dado: comeca no valor do MC
            v = float(sig[k])
            if k in ("fG", "fCB"):
                self.bounds[k] = [v, 0.0, 1.0]
            elif k in WIDTHS:
                self.bounds[k] = [v, v * lo_w, v * hi_w]
            else:
                self.bounds[k] = [v] + sorted([v * lo_f, v * hi_f])

    def _peak_names(self):
        out = []
        for k in self.peak_free:
            out += [f"peak_shift_{p['name']}" for p in self.peaks] if k == "peak_shift_each" else [k]
        return tuple(out)

    def _set_shape_names(self):
        self.shape_names = ("mu", "scale") + self.tails + COMB_PARS[self.comb] + (self._peak_names() if self.peaks else ())

    def sig_pars(self, sh):
        """Parametros do sinal: os do MC, com as caudas livres (float_tails) trocadas pelo valor do fit."""
        return self.sig if not self.tails else {**self.sig, **{k: sh[k] for k in self.tails}}

    def _set_species(self):
        self.species = ["sig", "comb"] + [p["name"] for p in self.peaks]
        self.labels = {"sig": "Signal", "comb": "Combinatorial"} | {p["name"]: p["label"] for p in self.peaks}

    def without(self, names):
        """Mesmo modelo sem os peakings `names`."""
        out = copy.copy(self)
        out.peaks = [p for p in self.peaks if p["name"] not in set(names)]
        out._set_species()
        out._set_shape_names()
        return out

    def with_comb(self, comb):
        """Mesmo modelo com outro combinatorio (exp | exp2)."""
        out = copy.copy(self)
        out.comb = comb
        out.bounds = dict(self.bounds)
        if comb == "exp":
            out.bounds["slope"] = list(self.slope_exp)
        out._set_shape_names()
        return out

    def peak_rows(self, x, sh=None):
        """Forma de cada peaking (a do MC); no dado, com peak_float: mu -> m_B + peak_stretch (mu - m_B) + peak_shift
        e as larguras x peak_scale."""
        sh = sh or {}
        st, k = sh.get("peak_stretch", 1.0), sh.get("peak_scale", 1.0)
        rows = []
        for p in self.peaks:
            v = dict(p["values"])
            d = sh.get(f"peak_shift_{p['name']}", sh.get("peak_shift", 0.0))
            v["mu"] = chreg.B_MASS_MEV + st * (v["mu"] - chreg.B_MASS_MEV) + d
            v["sigma1"], v["sigma2"] = v["sigma1"] * k, v["sigma2"] * k
            rows.append(massfit.double_cb_pdf(x, self.lo, self.hi, *[v[q] for q in massfit.DOUBLE_CB_PARS]))
        return rows

    def comb_pdf(self, x, sh):
        e1 = massfit.exponential_pdf(x, self.lo, self.hi, sh["slope"])
        if self.comb == "exp":
            return e1
        return sh["f_comb"] * e1 + (1 - sh["f_comb"]) * massfit.exponential_pdf(x, self.lo, self.hi, sh["slope2"])

    def shapes(self, x, sh, peak_rows=None):
        """Uma linha por especie: pdf normalizada em [lo, hi] avaliada em x; sh = {parametro de forma: valor}."""
        rows = [signal_pdf(x, self.sig_pars(sh), self.lo, self.hi, sh["mu"], sh["scale"]), self.comb_pdf(x, sh)]
        if peak_rows is None or (self.peak_free and self.peaks):
            peak_rows = self.peak_rows(x, sh)
        return np.vstack(rows + list(peak_rows))

    def sigma_eff(self, scale, sh=None):
        return sigma_eff(self.sig_pars(sh) if sh else self.sig, scale)


class Result:
    """Resultado de um fit (kind = "single" ou "simultaneous"). per_charge = parametros de forma do simultaneo que
    foram ajustados separados por carga (guardados como <par>_minus e <par>_plus)."""

    def __init__(self, model, mi, kind, data, per_charge=()):
        self.model, self.mi, self.kind, self.data = model, mi, kind, data
        self.per_charge = tuple(per_charge)
        self.values = {p: float(mi.values[p]) for p in mi.parameters}
        self.errors = {p: float(mi.errors[p]) for p in mi.parameters}
        self.valid = bool(mi.valid)
        self.at_limit = _at_limit(mi)
        self.parts = ["all"] if kind == "single" else ["minus", "plus"]

    def shape(self, part="all"):
        """{parametro de forma: valor} da parte; com per_charge, part = all da a media das duas cargas."""
        out = {}
        for k in self.model.shape_names:
            if k not in self.per_charge:
                out[k] = self.values[k]
            elif part in ("minus", "plus"):
                out[k] = self.values[f"{k}_{part}"]
            else:
                out[k] = 0.5 * (self.values[f"{k}_minus"] + self.values[f"{k}_plus"])
        return out

    def shape_errors(self):
        return {p: self.errors[p] for p in self.values if not p.startswith(("N_", "A_"))}

    def _cov(self, a, b):
        try:
            return float(self.mi.covariance[a, b])
        except Exception:
            return 0.0

    def yields(self, part="all"):
        """{especie: (valor, erro)} na parte (all / minus / plus)."""
        out = {}
        for s in self.model.species:
            n, en = self.values[f"N_{s}"], self.errors[f"N_{s}"]
            if self.kind == "single" or part == "all":
                out[s] = (n, en)
                continue
            a, ea = self.values[f"A_{s}"], self.errors[f"A_{s}"]
            k = 1.0 if part == "minus" else -1.0
            ga, gb = 0.5 * (1 + k * a), 0.5 * k * n
            var = ga ** 2 * en ** 2 + gb ** 2 * ea ** 2 + 2 * ga * gb * self._cov(f"N_{s}", f"A_{s}")
            out[s] = (0.5 * n * (1 + k * a), float(np.sqrt(max(var, 0.0))))
        return out

    def density(self, x, part="all"):
        """(total, {especie: curva}) em eventos/MeV."""
        rows = self.model.shapes(x, self.shape(part))
        y = self.yields(part)
        comps = {s: y[s][0] * r for s, r in zip(self.model.species, rows)}
        return sum(comps.values()), comps

    def window(self, nsigma=2.0, part="all"):
        sh = self.shape(part)
        h = nsigma * self.model.sigma_eff(sh["scale"], sh)
        return sh["mu"] - h, sh["mu"] + h

    def window_yields(self, nsigma=2.0, part="all"):
        """{especie: rendimento dentro de mu +- nsigma sigma_eff}."""
        lo, hi = self.window(nsigma, part)
        g = np.linspace(lo, hi, 2001)
        _, comps = self.density(g, part)
        return {s: float(massfit._trapz(c, g)) for s, c in comps.items()}

    def chi2(self, n_bins):
        """(chi2, ndf) somando as partes, bins com esperado >= 5."""
        chi2, nb = 0.0, 0
        for part in self.parts:
            c, d, _, _, _ = binned_chi2(self.data[part], lambda t, p=part: self.density(t, p)[0], self.model.lo,
                                        self.model.hi, n_bins, 0)
            chi2 += c
            nb += d
        return chi2, nb - int(self.mi.nfit)

    def summary(self, n_bins=100, nsigma=2.0):
        chi2, ndf = self.chi2(n_bins)
        out = {"kind": self.kind, "valid": self.valid, "edm": float(self.mi.fmin.edm), "at_limit": self.at_limit,
               "chi2": chi2, "ndf": int(ndf), "chi2_ndf": chi2 / ndf if ndf > 0 else None,
               "range_mev": [self.model.lo, self.model.hi], "species": list(self.model.species),
               "comb": self.model.comb, "per_charge": list(self.per_charge),
               "shape": {k: {"value": self.values[k], "error": e} for k, e in self.shape_errors().items()},
               "sigma_eff_mev": self.model.sigma_eff(self.shape()["scale"], self.shape()),
               "window_mev": list(self.window(nsigma)), "window_nsigma": nsigma, "yields": {}}
        for part in self.parts:
            y = self.yields(part)
            out["yields"][part] = {s: {"value": v, "error": e} for s, (v, e) in y.items()}
            out.setdefault("window_yields", {})[part] = self.window_yields(nsigma, part)
        if self.kind == "simultaneous":
            out["yields"]["all"] = {s: {"value": self.values[f"N_{s}"], "error": self.errors[f"N_{s}"]}
                                    for s in self.model.species}
            out["A_raw"] = {s: {"value": self.values[f"A_{s}"], "error": self.errors[f"A_{s}"]}
                            for s in self.model.species}
        return out


def _start_yields(model, m, peak_frac=0.02):
    n = max(len(m), 1)
    nsig = max(0.8 * float((np.abs(m - model.sig["m0"]) < 40).sum()) - 0.1 * n, 0.05 * n)
    st = {"sig": nsig, "comb": max(n - nsig, 1.0)}
    return st | {p["name"]: peak_frac * n for p in model.peaks}


def _fit_single(model, m, n_bins, start=None, fixed=None, peak_frac=0.02):
    from iminuit import Minuit
    m = np.asarray(m, float)
    m = m[(m > model.lo) & (m < model.hi)]
    x, cnt = _points(m, model.lo, model.hi, n_bins)
    peak_rows = model.peak_rows(x)
    sn = model.shape_names
    nsh = len(sn)
    names = list(sn) + [f"N_{s}" for s in model.species]

    def nll(*v):
        N = np.asarray(v[nsh:])
        P = model.shapes(x, dict(zip(sn, v[:nsh])), peak_rows)
        return N.sum() - np.sum(cnt * np.log(np.clip(N @ P, 1e-300, None)))

    sy = _start_yields(model, m, peak_frac)
    st = {p: model.bounds[p][0] for p in sn} | {f"N_{s}": sy[s] for s in model.species} | (start or {})
    st |= fixed or {}
    mi = Minuit(nll, *[st[p] for p in names], name=names)
    mi.errordef = Minuit.LIKELIHOOD
    for p in sn:
        mi.limits[p] = tuple(model.bounds[p][1:])
    for s in model.species:
        mi.limits[f"N_{s}"] = (0, 2 * len(m) + 10)
    for k in fixed or {}:
        mi.fixed[k] = True
    _minimize(mi)
    return Result(model, mi, "single", {"all": m})


def _best_single(model, m, n_bins, fixed, starts):
    """Fit simples a partir de cada chute dos rendimentos dos peakings (fracao do total) e, com peak_float, de cada
    chute da posicao dos peakings; fica o de menor NLL entre os validos (um minimo local com o peaking alargado
    comendo a cauda do sinal aparece quando a posicao parte longe da certa)."""
    shape_starts = [{}]
    shifts = [k for k in model.shape_names if k.startswith("peak_shift") and k not in (fixed or {})]
    if shifts:
        shape_starts = [{k: float(np.clip(v, *model.bounds[k][1:])) for k in shifts} for v in (0.0, -12.0, 12.0)]
    elif "peak_stretch" in model.shape_names and "peak_stretch" not in (fixed or {}):
        shape_starts = [{"peak_stretch": v} for v in (1.0, 1.25, 0.8)]
    fits = [_fit_single(model, m, n_bins, start=ss, fixed=fixed, peak_frac=f)
            for f in (starts if model.peaks else starts[:1]) for ss in shape_starts]
    ok = [r for r in fits if r.valid] or fits
    return min(ok, key=lambda r: r.mi.fval)


def _degenerate_exp2(res):
    lim = set(res.at_limit)
    return (not res.valid) or "f_comb" in lim or {"slope", "slope2"} <= lim


def fit(model, m, cfg=None, log=print, fixed=None, drop_small_peaks=True):
    """Fit estendido de todas as cargas; peaking com rendimento < min_peak_yield sai e o fit e refeito.
    fixed = {parametro de forma: valor} fica fixo (ex.: mu e scale do fit sem corte, no estudo do corte do MVA)."""
    cfg = cfg or load_config()
    n_bins, min_y = int(cfg.get("fit_bins", 1000)), float(cfg.get("min_peak_yield", 5.0))
    starts = [float(f) for f in cfg.get("peak_start_fractions", [0.02, 0.10])]
    while True:
        res = _best_single(model, m, n_bins, fixed, starts)
        if model.comb == "exp2":
            # exp2 so fica se for valida e melhorar o -log L em mais de 3 (razao de verossimilhanca, 2 parametros a
            # mais); senao (degenerada, invalida ou sem ganho) o combinatorio e uma exponencial so
            alt = _best_single(model.with_comb("exp"), m, n_bins, fixed, starts)
            gain = alt.mi.fval - res.mi.fval
            if (alt.valid or not res.valid) and (_degenerate_exp2(res) or gain < 3.0):
                log(f"[MASSA {model.channel}] combinatorio: uma exponencial so (exp2 valido = {res.valid}, no limite: "
                    f"{res.at_limit}, ganho em -log L = {gain:.1f}; exp valido = {alt.valid})")
                res, model = alt, alt.model
        if not drop_small_peaks:
            return res
        small = [p["name"] for p in model.peaks if res.values[f"N_{p['name']}"] < min_y]
        if not small:
            return res
        log(f"[MASSA {model.channel}] peaking(s) com rendimento < {min_y:g}: {small} -- fora do modelo, fit refeito")
        model = model.without(small)


def fit_simultaneous(model, m_minus, m_plus, cfg=None, start=None, per_charge=(), fixed=None):
    """Fit simultaneo B-/B+: forma comum (mu, scale e o combinatorio), N_s e A_s por especie.
    start = Result do fit simples (chute).
    per_charge = parametros de forma ajustados SEPARADOS por carga (ex.: ("mu",) -> mu_minus e mu_plus); vazio = a
    mesma forma nas duas cargas (o padrao).
    fixed = {parametro: valor} fixo no fit (ex.: {"A_xf_KPIPI": 0.0})."""
    from iminuit import Minuit
    cfg = cfg or load_config()
    n_bins = int(cfg.get("fit_bins", 1000))
    sn = model.shape_names
    per = tuple(per_charge or ())
    bad = [p for p in per if p not in sn]
    if bad:
        raise ValueError(f"fit_simultaneous: per_charge {bad} nao sao parametros de forma do modelo {list(sn)}")
    data = {}
    pts = {}
    for part, m in (("minus", m_minus), ("plus", m_plus)):
        m = np.asarray(m, float)
        data[part] = m[(m > model.lo) & (m < model.hi)]
        x, cnt = _points(data[part], model.lo, model.hi, n_bins)
        pts[part] = (x, cnt, model.peak_rows(x))
    shared = [p for p in sn if p not in per]
    split = [f"{p}_{part}" for p in per for part in ("minus", "plus")]
    nsh, nsp = len(shared) + len(split), len(model.species)
    names = shared + split + [f"N_{s}" for s in model.species] + [f"A_{s}" for s in model.species]

    def nll(*v):
        common = dict(zip(shared, v[:len(shared)]))
        own = dict(zip(split, v[len(shared):nsh]))
        N, A = np.asarray(v[nsh:nsh + nsp]), np.asarray(v[nsh + nsp:])
        out = N.sum()
        for part, sgn in (("minus", 1.0), ("plus", -1.0)):
            x, cnt, pr = pts[part]
            sh = common | {p: own[f"{p}_{part}"] for p in per}
            out -= np.sum(cnt * np.log(np.clip((0.5 * N * (1 + sgn * A)) @ model.shapes(x, sh, pr), 1e-300, None)))
        return out

    n_tot = len(data["minus"]) + len(data["plus"])
    if start is not None:
        sh0 = start.shape()
        st = {p: sh0[p] for p in sn} | {f"N_{s}": start.values[f"N_{s}"] for s in model.species}
    else:
        sy = _start_yields(model, np.concatenate([data["minus"], data["plus"]]))
        st = {p: model.bounds[p][0] for p in sn} | {f"N_{s}": sy[s] for s in model.species}
    st |= {f"{p}_{part}": st[p] for p in per for part in ("minus", "plus")}
    st |= {f"A_{s}": 0.0 for s in model.species}
    st |= fixed or {}
    unknown = [k for k in (fixed or {}) if k not in names]
    if unknown:
        raise ValueError(f"fit_simultaneous: fixed {unknown} nao sao parametros do fit ({names})")
    mi = Minuit(nll, *[st[p] for p in names], name=names)
    mi.errordef = Minuit.LIKELIHOOD
    for p in shared:
        mi.limits[p] = tuple(model.bounds[p][1:])
    for p in per:
        for part in ("minus", "plus"):
            mi.limits[f"{p}_{part}"] = tuple(model.bounds[p][1:])
    for s in model.species:
        mi.limits[f"N_{s}"] = (0, 2 * n_tot + 10)
        mi.limits[f"A_{s}"] = (-1.0, 1.0)
    for k in fixed or {}:
        mi.fixed[k] = True
    _minimize(mi)
    return Result(model, mi, "simultaneous", data, per_charge=per)


def fit_yields_only(res, m, n_retries=3):
    """Refit so dos rendimentos com a forma do fit fixa, por candidato (base dos sWeights). -> (Minuit, P)."""
    from iminuit import Minuit
    model = res.model
    P = model.shapes(m, res.shape())
    names = [f"N_{s}" for s in model.species]
    nll = lambda *N: np.sum(N) - np.sum(np.log(np.clip(np.asarray(N) @ P, 1e-300, None)))
    mi = Minuit(nll, *[max(res.values[n], 1.0) for n in names], name=names)
    mi.errordef = Minuit.LIKELIHOOD
    for n in names:
        mi.limits[n] = (0, 2 * len(m) + 10)
    _minimize(mi, 20000, n_retries)
    return mi, P


def sweights(P, N):
    """Pivk & Le Diberder: V^-1 = A A^T com A = P / (N.P); sw = V A (uma linha por especie)."""
    A = P / (N @ P)
    V = np.linalg.inv(A @ A.T)
    return V @ A, V


def binned_chi2(m, density, lo, hi, n_bins, n_par, w=None):
    """(chi2, ndf, bordas, contagens, esperado): Pearson com o esperado integrado no bin (media de 9 pontos),
    bins com esperado >= 5. density em eventos/MeV. Com pesos w, a variancia do bin e sum(w^2)."""
    edges = np.linspace(lo, hi, int(n_bins) + 1)
    counts = np.histogram(m, edges, weights=w)[0].astype(float)
    sub = edges[:-1, None] + (np.arange(9) + 0.5)[None, :] / 9 * np.diff(edges)[:, None]
    exp = np.diff(edges) * density(sub.ravel()).reshape(sub.shape).mean(1)
    var = exp if w is None else np.histogram(m, edges, weights=np.asarray(w, float) ** 2)[0]
    ok = (exp >= 5) & (var > 0)
    return float(((counts - exp)[ok] ** 2 / var[ok]).sum()), int(ok.sum()) - int(n_par), edges, counts, exp


# ---------------------------------------------------------------------------------------------------------- plots

COLORS = {"data": "black", "total": "black", "sig": "#1f4fd8", "comb": "#d62728", "pull": "#1f4fd8"}
PEAK_COLORS = ["#e6ac00", "#a67c00", "#ffd24d", "#c98a00", "#806000"]
FS = 40
RC = {"font.family": "serif", "mathtext.fontset": "stix", "font.size": FS - 4, "axes.labelsize": FS + 2,
      "xtick.labelsize": FS - 4, "ytick.labelsize": FS - 4, "legend.fontsize": FS - 8, "axes.linewidth": 2.5,
      "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
      "xtick.major.size": 12, "ytick.major.size": 12, "xtick.minor.size": 6, "ytick.minor.size": 6,
      "xtick.major.width": 2.0, "ytick.major.width": 2.0, "xtick.minor.visible": True, "ytick.minor.visible": True,
      "axes.formatter.useoffset": False, "legend.frameon": False}


def _hist(m, edges, wt=None):
    """(contagens, erros) -- com pesos, erro = sqrt(sum w^2)."""
    h = np.histogram(m, edges, weights=wt)[0].astype(float)
    e = np.sqrt(h) if wt is None else np.sqrt(np.histogram(m, edges, weights=np.asarray(wt, float) ** 2)[0])
    return h, e


def _panel(ax, axp, m, lo, hi, n_bins, total, comps, styles, log, y_top, data_label, wt=None, base=0.3):
    """Um painel (massa + pull). comps = {nome: f(x)} em eventos/MeV, styles = {nome: (rotulo, cor, ls, fill)}.
    base = piso do eixo y no log."""
    edges = np.linspace(lo, hi, int(n_bins) + 1)
    c, w = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    counts, errs = _hist(m, edges, wt)
    xg = np.linspace(lo, hi, 1500)
    base = base if log else 0.0
    for name, fn in comps.items():
        lab, col, ls, fill = styles[name]
        y = w * fn(xg)
        ax.plot(xg, y, color=col, lw=3.5, ls=ls, label=lab, zorder=5)
    ax.plot(xg, w * total(xg), color=COLORS["total"], lw=4, label="Total fit", zorder=6)
    ax.errorbar(c, counts, yerr=errs, fmt="o", color=COLORS["data"], ms=7, lw=2, capsize=0,
                label=data_label, zorder=10)
    ax.set_xlim(lo, hi)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(base, y_top)
    else:
        ax.set_ylim(0, y_top)
    ax.tick_params(labelbottom=False)
    sub = edges[:-1, None] + (np.arange(9) + 0.5)[None, :] / 9 * w
    exp = w * total(sub.ravel()).reshape(sub.shape).mean(1)
    sd = np.sqrt(exp) if wt is None else errs
    pull = np.divide(counts - exp, sd, out=np.zeros_like(exp), where=sd > 0)
    axp.bar(c, pull, width=w, color=COLORS["pull"], edgecolor="none")
    axp.axhline(0, color="black", lw=1.5)
    for v in (-3, 3):
        axp.axhline(v, color="#d62728", ls="--", lw=1.5)
    axp.set_xlim(lo, hi)
    axp.set_ylim(-5.5, 5.5)
    axp.set_yticks([-3, 0, 3])
    return float((counts + errs).max()) if len(counts) else 1.0


def _y_top(peak, log, frac_text=0.42, base=0.3):
    """Teto do eixo y com espaco livre (frac_text do eixo) pra caixa de texto e a legenda acima dos dados."""
    if log:
        span = np.log10(max(peak, 10 * base) / base)
        return base * 10 ** (span / (1 - frac_text))
    return peak / (1 - frac_text)


def _log_base(counts):
    """Piso do eixo y no log: 5% do menor bin com dado (no minimo 0.3) -- sem decadas vazias embaixo dos dados."""
    pos = np.asarray(counts, float)
    pos = pos[pos > 0]
    return max(0.3, 0.05 * float(pos.min())) if pos.size else 0.3


def _clear_text(fig, axes, artists, panels, hists, edges, log, base, y_top, pad=0.03):
    """Sobe o teto do eixo y (comum aos paineis) ate a caixa de texto e a legenda ficarem acima dos dados e da curva
    do fit que estao embaixo delas."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    lo, hi = edges[0], edges[-1]
    c, w = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    top = y_top
    for ax, arts, p, (h, e) in zip(axes, artists, panels, hists):
        for a in arts:
            bb = a.get_window_extent(r).transformed(ax.transAxes.inverted())
            x0, x1 = lo + (hi - lo) * max(bb.x0, 0.0), lo + (hi - lo) * min(bb.x1, 1.0)
            sel = (c > x0 - w) & (c < x1 + w)
            ymax = max(float((h + e)[sel].max()) if sel.any() else 0.0,
                       float(w * np.max(p["total"](np.linspace(x0, x1, 300)))))
            frac = bb.y0 - pad
            if ymax <= 0 or frac <= 0.1:
                continue
            top = max(top, base * 10 ** (np.log10(max(ymax, base) / base) / frac) if log else ymax / frac)
    if top > y_top:
        axes[0].set_ylim(base if log else 0.0, top)


def plot_panels(path, panels, lo, hi, xlabel, n_bins=100, log=False, data_label="Data", data=True,
                avoid_overlap=False):
    """Paineis lado a lado, COLADOS e com o MESMO eixo y (B- | B+, ou um painel so). Acima do primeiro painel
    'LHCb unofficial' (data=True) ou 'LHCb MC'; o decaimento de cada painel ("title") acima, a direita.

    panels: [{"m", "w" (pesos ou None), "total", "comps", "styles", "title", "box": [linhas], "legend": bool}].
    avoid_overlap: o teto do eixo y sobe ate a caixa de texto e a legenda nao encostarem nos dados."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from utils_selections.plotting import header

    n = len(panels)
    edges = np.linspace(lo, hi, int(n_bins) + 1)
    hists = [_hist(p["m"], edges, p.get("w")) for p in panels]
    peak = max(float((h + e).max()) for h, e in hists)
    base = _log_base(np.concatenate([h for h, _ in hists]))
    y_top = _y_top(peak, log, base=base)
    w = edges[1] - edges[0]
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(16 * n, 14))
        gs = fig.add_gridspec(2, n, height_ratios=[4, 1.1], hspace=0.04, wspace=0.0)
        ax0 = axp0 = None
        axes, artists = [], []
        for i, p in enumerate(panels):
            ax = fig.add_subplot(gs[0, i], sharey=ax0)
            axp = fig.add_subplot(gs[1, i], sharey=axp0, sharex=ax)
            ax0, axp0 = ax0 or ax, axp0 or axp
            _panel(ax, axp, p["m"], lo, hi, n_bins, p["total"], p["comps"], p["styles"], log, y_top, data_label,
                   wt=p.get("w"), base=base)
            if i == 0:
                header(ax, None, data, fontsize=FS)
            if p.get("title"):
                ax.text(1.0, 1.01, p["title"], transform=ax.transAxes, ha="right", va="bottom", fontsize=FS - 2)
            box = list(p.get("box") or [])
            arts = [ax.text(0.04, 0.95, "\n".join(box), transform=ax.transAxes, va="top", ha="left", fontsize=FS - 8,
                            linespacing=1.35)] if box else []
            if p.get("legend", i == n - 1):
                arts.append(ax.legend(loc="upper right", fontsize=FS - 10, handlelength=1.8, borderaxespad=0.8))
            axes.append(ax)
            artists.append(arts)
            axp.set_xlabel(xlabel)
            if i == 0:
                ax.set_ylabel(rf"Candidates / ({w:.1f} MeV/$c^2$)")
                axp.set_ylabel("Pull", fontsize=FS - 6)
            else:
                ax.tick_params(labelleft=False)
                axp.tick_params(labelleft=False)
            axp.xaxis.set_major_locator(MaxNLocator(nbins=6, prune="upper" if i < n - 1 else None))
        if avoid_overlap:
            _clear_text(fig, axes, artists, panels, hists, edges, log, base, y_top)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return path


def styles_of(model):
    st = {"sig": (model.labels["sig"], COLORS["sig"], "--", False),
          "comb": (model.labels["comb"], COLORS["comb"], ":", False)}
    for j, p in enumerate(model.peaks):
        st[p["name"]] = (p["label"], PEAK_COLORS[j % len(PEAK_COLORS)], "-.", False)
    return st


def _fmt_pm(v, e, fmt):
    # "{,}": no mathtext a virgula sozinha ganha um espaco depois ("698, 815"); entre chaves fica "698,815"
    return rf"{format(v, fmt)} \pm {format(e, fmt)}".replace(",", "{,}")


def plot_result(path, res, box_lines=None, n_bins=100, log=False, data_label="Data", show_yield=True,
                show_a_raw=True):
    """Fit simples (1 painel) ou simultaneo (B- | B+ colados, mesmo eixo y)."""
    model = res.model
    styles = styles_of(model)
    chi2, ndf = res.chi2(n_bins)
    panels = []
    for i, part in enumerate(res.parts):
        y = res.yields(part)
        box = [rf"$\chi^2$/ndf = {chi2 / max(ndf, 1):.2f}"] if i == 0 else []
        box += list((box_lines or {}).get(part, []))
        if show_yield:
            sign = PARTS_LABEL[part]
            nlab = rf"N_{{sig}}(B^{{{sign}}})" if sign else r"N_{sig}"
            box.append(rf"${nlab} = {_fmt_pm(y['sig'][0], y['sig'][1], ',.0f')}$")
        if "mu" in res.per_charge and part in ("minus", "plus"):
            box.append(rf"$\mu = {_fmt_pm(res.values[f'mu_{part}'], res.errors[f'mu_{part}'], '.1f')}$ MeV/$c^2$")
        if i == 0 and res.kind == "simultaneous" and show_a_raw:
            box.append(rf"$A_{{raw}} = {_fmt_pm(res.values['A_sig'], res.errors['A_sig'], '.4f')}$")
        comps = {s: (lambda x, s=s, p=part: res.density(x, p)[1][s]) for s in model.species}
        panels.append({"m": res.data[part], "total": lambda x, p=part: res.density(x, p)[0], "comps": comps,
                       "styles": styles, "title": charge_decay(model.channel, part), "box": box,
                       "legend": i == len(res.parts) - 1})
    return plot_panels(path, panels, model.lo, model.hi, mass_xlabel(model.channel), n_bins, log, data_label)


def plot_signal_mc(path, m, sig_fit, channel, n_bins=100, log=False, w=None):
    lo, hi = sig_fit["range_mev"]
    v = sig_fit["values"]
    m = np.asarray(m, float)
    sel = (m > lo) & (m < hi)
    m, w = m[sel], (None if w is None else np.asarray(w, float)[sel])
    n = len(m) if w is None else float(w.sum())
    styles = {"sig": ("Signal shape", COLORS["sig"], "--", False)}
    box = [rf"$\chi^2$/ndf = {sig_fit['chi2_ndf']:.2f}", "MC signal" + (r" ($w_{MC}$)" if w is not None else ""),
           rf"$\mu = {v['m0']:.1f}$ MeV/$c^2$", rf"$\sigma_{{eff}} = {sig_fit['sigma_eff_mev']:.1f}$ MeV/$c^2$"]
    f = lambda x: n * signal_pdf(x, v, lo, hi)
    return plot_panels(path, [{"m": m, "w": w, "total": f, "comps": {}, "styles": styles, "box": box, "legend": True,
                               "title": chreg.get(channel).decay_latex}],
                       lo, hi, mass_xlabel(channel), n_bins, log, "MC", data=False)


def plot_peak(path, pk, channel, n_bins=80):
    lo, hi = pk["range"]
    v = pk["values"]
    n = len(pk["m"])
    f = lambda x: n * massfit.double_cb_pdf(x, lo, hi, *[v[k] for k in massfit.DOUBLE_CB_PARS])
    box = [pk["label"] + " (MC)", rf"$\mu = {v['mu']:.1f}$ MeV/$c^2$",
           rf"$\sigma_{{eff}} = {pk['fit']['sigma_eff_mev']:.1f}$ MeV/$c^2$", rf"$N_{{MC}} = {n:,}$"]
    return plot_panels(path, [{"m": pk["m"], "total": f, "comps": {}, "styles": {}, "box": box, "legend": True,
                               "title": chreg.get(channel).decay_latex}],
                       lo, hi, mass_xlabel(channel), n_bins, False, "MC", data=False)


def plain(x):
    """numpy -> tipos do YAML."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    return x


def write_yaml(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(plain(obj), f, sort_keys=False, allow_unicode=True)
    return path
