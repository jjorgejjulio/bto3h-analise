"""Ferramentas do veto do D0: nome e classe das variaveis (true / misID), deslocamento de massa da troca de hipotese,
borda cinematica, leitura dos fits (fit_results_<CH>.yaml) e o formato do corte. As janelas sao calculadas em
utils_selections/veto_config.py."""

import math
import os

import yaml

from . import channels as chreg
from . import datasets
from . import masses

CLASSES = ("true", "mis")
ROUND_MEV = 4


def load_config(path=None):
    """{"fit_quality", "n_sigma", "check"} de configs/veto/veto_windows.yaml."""
    from . import veto_config
    s = veto_config.load_settings(path)
    return {"fit_quality": s["fit_quality"], "n_sigma": s["n_sigma"], "check": s["check"]}


# ------------------------------------------------------------------------------------------------- variaveis

def parse(var, channel):
    """Massa NATIVA de dois corpos de um canal -> {"pair", "species": hipotese do canal, "hyp": hipotese da variavel,
    "class", "swapped": [posicoes trocadas]}.

    B_M13_piK no KKK: par (1, 3), p1 = pi, p3 = K -> hyp = (PI, K, K), 'mis' (trocou o traco 1). B_M13_KK no KKK:
    a propria hipotese do canal, 'true'. O nome nao leva o canal: quem chama diz de qual canal e."""
    ch = chreg.get(channel)
    try:
        v = masses.variable_info(var, ch.name)
    except ValueError as e:
        raise ValueError(f"{var!r} nao e massa nativa de dois corpos B_M<ij>_<si><sj> ({e})") from None
    hyp, pair = v["hyp"], v["pair"]
    swapped = [k for k in pair if hyp[k - 1] != ch.species[k - 1]]
    return {"variable": var, "channel": ch.name, "pair": pair, "species": ch.species, "hyp": tuple(hyp),
            "class": "mis" if swapped else "true", "swapped": swapped}


def vclass(var, channel):
    return parse(var, channel)["class"]


def mass_shift_mev2(info):
    """m_canal^2 - m_real^2 dos tracos trocados do par (MeV^2): > 0 = a reflexao fica ACIMA na hipotese do canal."""
    m = chreg.MASS_MEV
    return sum(m[info["species"][k - 1]] ** 2 - m[info["hyp"][k - 1]] ** 2 for k in info["swapped"])


def misid_edge_mev(info, d0_mass_mev):
    """Borda cinematica (MeV) da reflexao do D0 com misID na hipotese do canal: sqrt(m_D0^2 + m_c^2 - m_r^2)."""
    return math.sqrt(d0_mass_mev ** 2 + mass_shift_mev2(info))


def _key(info):
    return info["pair"], tuple(info["hyp"][k - 1] for k in info["pair"])


def _mirror_key(info):
    """Chave da variavel espelho pela troca p1 <-> p2."""
    swap = {1: 2, 2: 1, 3: 3}
    sp = {swap[k]: info["hyp"][k - 1] for k in info["pair"]}
    pair = tuple(sorted(sp))
    return pair, tuple(sp[k] for k in pair)


def are_mirrors(v1, v2, channel):
    """True se v2 e a imagem de v1 pela troca p1 <-> p2 E p1, p2 sao particulas identicas (KKK, PIPIPI) -- so ai a
    simetrizacao (sortear m13 <-> m23 por evento) junta duas vezes a MESMA distribuicao."""
    ch = chreg.get(channel)
    if (1, 2) not in ch.identical_pairs:
        return False
    a, b = parse(v1, ch.name), parse(v2, ch.name)
    return _mirror_key(a) == _key(b)


def channel_variables(channel, veto_config_path=None):
    """Variaveis vetadas do canal = todas as de variable_pairs de configs/veto/veto_<CH>.yaml (ordem do YAML)."""
    ch = chreg.assert_veto_allowed(channel, "veto uniforme").name
    path = veto_config_path or os.path.join(datasets.FINAL_DIR, "configs", "veto", f"veto_{ch}.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    out = []
    for study in (cfg.get("step5_charm_veto_study") or {}).get("veto_studies") or []:
        for pair in study.get("variable_pairs") or []:
            for var in pair[:2]:
                parse(var, ch)
                if var not in out:
                    out.append(var)
    if not out:
        raise ValueError(f"{path}: nenhuma variavel em veto_studies[].variable_pairs -- {ch} ficaria sem veto")
    return out


# ------------------------------------------------------------------------------------------------------ fits

def fit_results_path(channel, results_root=None):
    root = results_root if results_root is not None else datasets.results_root()
    ch = chreg.get(channel).name
    return os.path.join(root, f"RESULTS_{ch}", "VETO", f"fit_results_{ch}.yaml")


def load_fits(channel, results_root=None, path=None):
    """{variavel: fit} do fit_results_<CH>.yaml (a chave _SYM vira o nome da variavel). None se nao existe."""
    path = path or fit_results_path(channel, results_root)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    out = {}
    for key, fit in raw.items():
        var = key[:-len("_SYM")] if key.endswith("_SYM") else key
        out[var] = dict(fit or {})
    return out


def fit_problem(fit, quality):
    """Motivo pelo qual o fit NAO entra na media (None = fit bom)."""
    if fit.get("window_from"):
        return f"copia da janela de {fit['window_from']} (nao e fit proprio)"
    try:
        mu, sig = float(fit["mu"]), float(fit["sigma_eff"])
    except (KeyError, TypeError, ValueError):
        return "sem mu/sigma_eff"
    if not (math.isfinite(mu) and math.isfinite(sig)):
        return "mu/sigma_eff nao finito"
    if abs(mu - chreg.D0_MASS_MEV) > float(quality["max_mu_offset_mev"]):
        return f"|mu - m_D0| = {abs(mu - chreg.D0_MASS_MEV):.2f} MeV > {quality['max_mu_offset_mev']}"
    lo, hi = (float(x) for x in quality["sigma_eff_mev"])
    if not lo <= sig <= hi:
        return f"sigma_eff = {sig:.2f} MeV fora de [{lo:g}, {hi:g}]"
    chi2 = fit.get("chi2_ndf")
    if quality.get("chi2_ndf_max") is not None and chi2 is not None and float(chi2) > float(quality["chi2_ndf_max"]):
        return f"chi2/ndf = {float(chi2):.2f} > {quality['chi2_ndf_max']}"
    if quality.get("reject_at_limit") and fit.get("at_limit"):
        return f"parametro no limite do fit: {', '.join(fit['at_limit'])}"
    return None


def window_term(var, lo, hi):
    """Corte de UMA variavel: fica fora de (lo, hi). NaN e cortado, como antes (abs(NaN - mu) > w era false)."""
    return f"({var} < {lo:.{ROUND_MEV}f} || {var} > {hi:.{ROUND_MEV}f})"


def expression(entries):
    return " && ".join(window_term(e["variable"], e["lo_mev"], e["hi_mev"]) for e in entries)
