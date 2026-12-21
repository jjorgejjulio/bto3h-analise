"""Reflexoes (mis-ID) numa regiao de massa, a partir das massas NATIVAS da tupla (utils_selections/masses.py)."""

import itertools

import numpy as np

from . import channels as chreg
from . import masses


def hypotheses(channel):
    """Hipoteses (especie por posicao p1, p2, p3) das reflexoes no canal."""
    ch = chreg.get(channel)
    pos = {q: [i for i, c in enumerate(ch.charges) if c == q] for q in (+1, -1)}
    out = []
    for name in chreg.family_channels(ch.family):
        src = chreg.get(name)
        by_q = {q: [s for s, c in zip(src.species, src.charges) if c == q] for q in (+1, -1)}
        for same in sorted(set(itertools.permutations(by_q[+1]))):
            for opp in sorted(set(itertools.permutations(by_q[-1]))):
                sp = [None] * 3
                for i, s in zip(pos[+1], same):
                    sp[i] = s
                for i, s in zip(pos[-1], opp):
                    sp[i] = s
                sp = tuple(sp)
                if sp != ch.species and sp not in out:
                    out.append(sp)
    return out


def mass_columns(channel):
    """Branches nativas de 3 corpos das hipoteses das reflexoes do canal (ex. KPIPI: B_M_piKpi, B_M_KKK, ...)."""
    return [masses.three_body(sp) for sp in hypotheses(channel)]


def keep_expression(channel, window_mev):
    """Filtro do ROOT (texto): true = candidato FORA de todas as reflexoes. None se window_mev for None/0."""
    if not window_mev:
        return None
    mb, w = chreg.B_MASS_MEV, float(window_mev)
    terms = [f"(std::abs({col} - {mb!r}) < {w!r})" for col in mass_columns(channel)]
    return "!(" + " || ".join(terms) + ")"


def keep_mask(df, channel, window_mev):
    """O mesmo que keep_expression, em numpy: df (DataFrame/dict) com as branches de mass_columns(channel) em MeV ->
    mascara booleana (True = fica)."""
    cols = mass_columns(channel)
    n = len(np.asarray(df[cols[0]]))
    keep = np.ones(n, dtype=bool)
    if not window_mev:
        return keep
    for col in cols:
        keep &= np.abs(np.asarray(df[col], dtype=float) - chreg.B_MASS_MEV) >= float(window_mev)
    return keep
