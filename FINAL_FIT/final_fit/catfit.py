"""Fit simultaneo por categorias: bloco de run x carga do B.

A posicao e a largura do pico mudam com o periodo (alinhamento de cada bloco de run) e com a carga (o vies na
curvatura dos tracos tem o sinal da carga). Uma forma so para B- e B+ e para todos os blocos deixa estrutura nos
pulls. Aqui cada categoria (b, q) usa a forma do sinal do MC do bloco b, e cada parametro de forma do modelo de massa
fica num grupo (final_fit.yaml, simultaneous):
  per_category  um valor por bloco x carga (padrao: mu e scale)
  per_charge    um valor por carga, comum aos blocos (padrao: as caudas livres do sinal)
  per_block     um valor por bloco, comum as cargas (padrao: nenhum)
  o resto       comum a tudo (o combinatorio e a forma dos peakings)
Rendimentos: N_<especie>_<bloco>; com as duas cargas, A_<especie> comum aos blocos:
  N(b, B-) = N_b (1 + A) / 2,  N(b, B+) = N_b (1 - A) / 2."""

import numpy as np

from fits import bmass

CHARGES = ("minus", "plus")
SIGN = {"minus": 1.0, "plus": -1.0}
GROUPS = ("category", "charge", "block")


class CatFit:
    """Categorias, nomes dos parametros e a -log L estendida."""

    def __init__(self, models, data, groups):
        self.models = dict(models)
        self.blocks = list(self.models)
        self.charges = [q for q in CHARGES if any(c[1] == q for c in data)]
        self.two = len(self.charges) == 2
        self.cats = [(b, q) for b in self.blocks for q in self.charges]
        self.data = {c: np.asarray(data.get(c, []), float) for c in self.cats}
        self.model = self.models[self.blocks[0]]
        self.species = list(self.model.species)
        self.shape_names = tuple(self.model.shape_names)
        for b, mb in self.models.items():
            if tuple(mb.shape_names) != self.shape_names or list(mb.species) != self.species:
                raise ValueError(f"catfit: o modelo do bloco {b} tem outros parametros ou especies")
        self.groups = {g: tuple(groups.get(g) or ()) for g in GROUPS}
        self.pmap = {c: {p: self._name(p, *c) for p in self.shape_names} for c in self.cats}
        self.shape_params, self.bound_of = [], {}
        for c in self.cats:
            for p, n in self.pmap[c].items():
                if n not in self.bound_of:
                    self.shape_params.append(n)
                    self.bound_of[n] = self.models[c[0]].bounds[p]
        self.yield_params = [self.yname(s, b) for b in self.blocks for s in self.species]
        self.asym_params = [f"A_{s}" for s in self.species] if self.two else []
        self.names = self.shape_params + self.yield_params + self.asym_params

    def group(self, p):
        return next((g for g in GROUPS if p in self.groups[g]), "shared")

    def _name(self, p, b, q):
        g = self.group(p)
        tags = {"category": [b, q], "charge": [q], "block": [b]}.get(g, [])
        if len(self.blocks) == 1:
            tags = [t for t in tags if t != b]
        if not self.two:
            tags = [t for t in tags if t != q]
        return "_".join([p] + tags)

    def yname(self, s, b):
        return f"N_{s}_{b}" if len(self.blocks) > 1 else f"N_{s}"

    def frac(self, q, A):
        return 0.5 * (1.0 + SIGN[q] * A) if self.two else 1.0

    def shape(self, c, values):
        return {p: values[n] for p, n in self.pmap[c].items()}

    def cat_yields(self, c, values):
        b, q = c
        return {s: values[self.yname(s, b)] * self.frac(q, values.get(f"A_{s}", 0.0)) for s in self.species}

    def default_start(self):
        st = {n: self.bound_of[n][0] for n in self.shape_params}
        for b in self.blocks:
            m = np.concatenate([self.data[(b, q)] for q in self.charges])
            sy = bmass._start_yields(self.models[b], m)
            st |= {self.yname(s, b): sy[s] for s in self.species}
        return st | {a: 0.0 for a in self.asym_params}

    def start_from(self, block_fits):
        """Chute a partir dos fits simples de cada bloco (todas as cargas juntas)."""
        st = {}
        for c in self.cats:
            r = block_fits.get(c[0])
            if r is None:
                continue
            for p, n in self.pmap[c].items():
                st.setdefault(n, r.values[p])
        for b in self.blocks:
            r = block_fits.get(b)
            if r is None:
                continue
            n_b = sum(len(self.data[(b, q)]) for q in self.charges)
            f = n_b / max(len(r.data["all"]), 1)
            st |= {self.yname(s, b): r.values[f"N_{s}"] * f for s in self.species}
        return st

    def limits(self):
        out = {n: tuple(self.bound_of[n][1:]) for n in self.shape_params}
        for b in self.blocks:
            n_b = sum(len(self.data[(b, q)]) for q in self.charges)
            out |= {self.yname(s, b): (0.0, 2.0 * n_b + 10.0) for s in self.species}
        return out | {a: (-1.0, 1.0) for a in self.asym_params}

    def nll(self, n_bins):
        lo, hi = self.model.lo, self.model.hi
        idx = {n: i for i, n in enumerate(self.names)}
        rows = []
        for c in self.cats:
            x, cnt = bmass._points(self.data[c], lo, hi, n_bins)
            mb = self.models[c[0]]
            rows.append((c[1], mb, x, cnt, mb.peak_rows(x), [idx[self.pmap[c][p]] for p in self.shape_names],
                         [idx[self.yname(s, c[0])] for s in self.species]))
        ia = [idx[a] for a in self.asym_params]
        sn = self.shape_names

        def f(*v):
            v = np.asarray(v, float)
            out = 0.0
            for q, mb, x, cnt, pr, ish, iy in rows:
                N = v[iy] * (0.5 * (1.0 + SIGN[q] * v[ia]) if ia else 1.0)
                out += N.sum()
                if len(x):
                    dens = N @ mb.shapes(x, dict(zip(sn, v[ish])), pr)
                    out -= np.sum(cnt * np.log(np.clip(dens, 1e-300, None)))
            return out

        return f


class CatResult:
    """Resultado do fit por categorias, com as projecoes (todas as cargas, uma carga, um bloco) para os plots."""

    def __init__(self, cf, mi):
        self.cf, self.mi = cf, mi
        self.model = cf.model
        self.kind = "categories"
        self.values = {p: float(mi.values[p]) for p in mi.parameters}
        self.errors = {p: float(mi.errors[p]) for p in mi.parameters}
        self.valid = bool(mi.valid)
        self.at_limit = bmass._at_limit(mi)
        self.parts = list(cf.charges)

    def cats(self, part="all", blocks=None):
        return [c for c in self.cf.cats if (part == "all" or c[1] == part) and (blocks is None or c[0] in blocks)]

    def data(self, part="all", blocks=None):
        arrs = [self.cf.data[c] for c in self.cats(part, blocks)]
        return np.concatenate(arrs) if arrs else np.zeros(0)

    def cat_density(self, x, c):
        rows = self.cf.models[c[0]].shapes(x, self.cf.shape(c, self.values))
        y = self.cf.cat_yields(c, self.values)
        return {s: y[s] * r for s, r in zip(self.cf.species, rows)}

    def density(self, x, part="all", blocks=None):
        """(total, {especie: curva}) em eventos/MeV, somando as categorias da projecao."""
        x = np.asarray(x, float)
        comps = {s: np.zeros_like(x) for s in self.cf.species}
        for c in self.cats(part, blocks):
            for s, r in self.cat_density(x, c).items():
                comps[s] = comps[s] + r
        return sum(comps.values()), comps

    def _error(self, grad):
        free = [n for n in grad if not self.mi.fixed[n]]
        cov = self.mi.covariance
        if not free:
            return 0.0
        if cov is None:
            return float(np.sqrt(sum((grad[n] * self.errors[n]) ** 2 for n in free)))
        g = np.array([grad[n] for n in free])
        C = np.array([[cov[a, b] for b in free] for a in free])
        return float(np.sqrt(max(g @ C @ g, 0.0)))

    def yields(self, part="all", blocks=None):
        """{especie: (valor, erro)} na projecao, com o erro da matriz de covariancia."""
        out = {}
        for s in self.cf.species:
            val, grad = 0.0, {}
            for b, q in self.cats(part, blocks):
                n = self.values[self.cf.yname(s, b)]
                a = self.values.get(f"A_{s}", 0.0)
                f = self.cf.frac(q, a)
                val += n * f
                grad[self.cf.yname(s, b)] = grad.get(self.cf.yname(s, b), 0.0) + f
                if self.cf.two:
                    grad[f"A_{s}"] = grad.get(f"A_{s}", 0.0) + 0.5 * SIGN[q] * n
            out[s] = (val, self._error(grad))
        return out

    def mu_of(self, part="all", blocks=None):
        """mu da projecao: a media dos mu das categorias pesada pelo sinal de cada uma (erro sem as correlacoes)."""
        w = {}
        for c in self.cats(part, blocks):
            n = self.cf.pmap[c]["mu"]
            w[n] = w.get(n, 0.0) + self.cf.cat_yields(c, self.values)["sig"]
        tot = sum(w.values())
        if tot <= 0:
            return None
        val = sum(wi * self.values[n] for n, wi in w.items()) / tot
        err = float(np.sqrt(sum((wi / tot * self.errors[n]) ** 2 for n, wi in w.items())))
        return val, err

    def n_params(self, cats):
        """Parametros livres que mexem nas categorias cats."""
        names = {n for c in cats for n in self.cf.pmap[c].values()}
        names |= {self.cf.yname(s, c[0]) for c in cats for s in self.cf.species}
        names |= set(self.cf.asym_params) if len({c[1] for c in cats}) == 2 else set()
        return sum(1 for n in names if not self.mi.fixed[n])

    def chi2(self, n_bins, blocks=None):
        """(chi2, ndf) somando os histogramas de cada categoria (bins com esperado >= 5)."""
        cats = self.cats("all", blocks)
        chi2, nb = 0.0, 0
        for c in cats:
            dens = lambda t, c=c: sum(self.cat_density(t, c).values())
            c2, nd = bmass.binned_chi2(self.cf.data[c], dens, self.model.lo, self.model.hi, n_bins, 0)[:2]
            chi2, nb = chi2 + c2, nb + nd
        return chi2, nb - self.n_params(cats)

    def summary(self, n_bins=100):
        chi2, ndf = self.chi2(n_bins)
        out = {"kind": self.kind, "valid": self.valid, "edm": float(self.mi.fmin.edm), "at_limit": self.at_limit,
               "chi2": chi2, "ndf": int(ndf), "chi2_ndf": chi2 / ndf if ndf > 0 else None,
               "range_mev": [self.model.lo, self.model.hi], "species": list(self.cf.species), "comb": self.model.comb,
               "blocks": list(self.cf.blocks), "charges": list(self.cf.charges),
               "groups": {g: [p for p in self.cf.shape_names if self.cf.group(p) == g] for g in GROUPS + ("shared",)},
               "shape": {n: {"value": self.values[n], "error": self.errors[n]} for n in self.cf.shape_params},
               "yields": {}}
        for part in ["all"] + self.parts:
            out["yields"][part] = {s: {"value": v, "error": e} for s, (v, e) in self.yields(part).items()}
        if self.cf.two:
            out["A_raw"] = {s: {"value": self.values[a], "error": self.errors[a]}
                            for s, a in zip(self.cf.species, self.cf.asym_params)}
        out["per_block"] = {}
        for b in self.cf.blocks:
            c2, nd = self.chi2(n_bins, [b])
            row = {"chi2_ndf": c2 / nd if nd > 0 else None,
                   "N_sig": {part: dict(zip(("value", "error"), self.yields(part, [b])["sig"]))
                             for part in ["all"] + self.parts}}
            for p in ("mu", "scale"):
                row[p] = {q: self.values[self.cf.pmap[(b, q)][p]] for q in self.cf.charges}
            out["per_block"][b] = row
        return out


def fit(models, data, groups, cfg=None, start=None, fixed=None):
    """Fit por categorias. models = {bloco: Model} (mesmos parametros e especies), data = {(bloco, carga): massas},
    start = {parametro: chute}, fixed = {parametro: valor} fixo."""
    from iminuit import Minuit
    cfg = cfg or bmass.load_config()
    cf = CatFit(models, data, groups)
    unknown = [k for k in (fixed or {}) if k not in cf.names]
    if unknown:
        raise ValueError(f"catfit: fixed {unknown} nao sao parametros do fit ({cf.names})")
    st = cf.default_start() | {k: v for k, v in (start or {}).items() if k in cf.names} | (fixed or {})
    lim = cf.limits()
    for n, (a, b) in lim.items():
        st[n] = float(np.clip(st[n], a, b))
    mi = Minuit(cf.nll(int(cfg.get("fit_bins", 1000))), *[st[n] for n in cf.names], name=cf.names)
    mi.errordef = Minuit.LIKELIHOOD
    for n, ab in lim.items():
        mi.limits[n] = ab
    for k in fixed or {}:
        mi.fixed[k] = True
    bmass._minimize(mi)
    return CatResult(cf, mi)


def plot(path, res, parts=("all",), blocks=None, box_lines=None, n_bins=100, log=False, show_yield=True,
         show_a_raw=True):
    """Projecao do fit: B- | B+ colados (parts = cargas) ou um painel (parts = ("all",)), nos blocos `blocks`."""
    model = res.model
    styles = bmass.styles_of(model)
    chi2, ndf = res.chi2(n_bins, blocks)
    panels = []
    for i, part in enumerate(parts):
        y = res.yields(part, blocks)
        box = [rf"$\chi^2$/ndf = {chi2 / max(ndf, 1):.2f}"] if i == 0 else []
        box += list((box_lines or {}).get(part, []))
        if show_yield:
            sign = bmass.PARTS_LABEL[part]
            nlab = rf"N_{{sig}}(B^{{{sign}}})" if sign else r"N_{sig}"
            box.append(rf"${nlab} = {bmass._fmt_pm(y['sig'][0], y['sig'][1], ',.0f')}$")
        mu = res.mu_of(part, blocks) if part in CHARGES else None
        if mu is not None:
            box.append(rf"$\mu = {bmass._fmt_pm(mu[0], mu[1], '.1f')}$ MeV/$c^2$")
        if i == 0 and len(parts) == 2 and res.cf.two and show_a_raw:
            box.append(rf"$A_{{raw}} = {bmass._fmt_pm(res.values['A_sig'], res.errors['A_sig'], '.4f')}$")
        comps = {s: (lambda x, s=s, p=part: res.density(x, p, blocks)[1][s]) for s in model.species}
        panels.append({"m": res.data(part, blocks), "total": lambda x, p=part: res.density(x, p, blocks)[0],
                       "comps": comps, "styles": styles, "title": bmass.charge_decay(model.channel, part), "box": box,
                       "legend": i == len(parts) - 1})
    return bmass.plot_panels(path, panels, model.lo, model.hi, bmass.mass_xlabel(model.channel), n_bins, log,
                             avoid_overlap=True)
