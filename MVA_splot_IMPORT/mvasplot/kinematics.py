"""Square Dalitz (m', theta') e veto de reflexoes."""

import itertools

import numpy as np

from . import config


def calculate_kinematics(s12, s13, mP, m1, m2, m3):
    """m' do par (1, 2) e theta' = angulo entre a particula 3 e a 1 no repouso do par (1, 2), com s13 = m^2(1, 3).
    Vale tambem para 1 e 2 de especies diferentes (KPIK: par pi+ K-)."""
    m12 = np.sqrt(s12)
    mMin, mMax = m1 + m2, mP - m3
    x = 2.0 * (m12 - mMin) / (mMax - mMin) - 1.0
    mPrime = np.arccos(np.clip(x, -1.0, 1.0)) / np.pi
    E1 = (s12 + m1 ** 2 - m2 ** 2) / (2.0 * m12)
    E3 = (mP ** 2 - s12 - m3 ** 2) / (2.0 * m12)
    lam1 = np.maximum(s12 ** 2 + m1 ** 4 + m2 ** 4 - 2 * (s12 * m1 ** 2 + s12 * m2 ** 2 + m1 ** 2 * m2 ** 2), 0)
    lam2 = np.maximum(mP ** 4 + s12 ** 2 + m3 ** 4 - 2 * (mP ** 2 * s12 + mP ** 2 * m3 ** 2 + s12 * m3 ** 2), 0)
    pstar, qstar = np.sqrt(lam1) / (2.0 * m12), np.sqrt(lam2) / (2.0 * m12)
    cosT_raw = (s13 - m3 ** 2 - m1 ** 2 - 2.0 * E3 * E1) / (-2.0 * pstar * qstar)
    thetaPrime = np.arccos(np.clip(cosT_raw, -1.0, 1.0)) / np.pi
    return mPrime, thetaPrime, cosT_raw


def _pair(i, j):
    return f"{min(i, j)}{max(i, j)}"


def sqdp_columns(cfg, ch):
    """Branches do square Dalitz: as massas de dois corpos e a do B, ou os momentos se branches.two_body_mass e null."""
    if not config.branch_spec(cfg, "two_body_mass", ch.name):
        return momentum_branches(cfg, ch.name)
    a, b, c = ch.sq
    return [config.branch(cfg, "two_body_mass", ch.name, ij=_pair(a, b)),
            config.branch(cfg, "two_body_mass", ch.name, ij=_pair(a, c)),
            config.branch(cfg, "mass", ch.name)]


def masses_from_momenta(df, cfg, ch, *groups):
    """Massa invariante de cada grupo de tracos, com as massas das especies do canal."""
    p = {i: [df[config.branch(cfg, "track_momentum", ch.name, i=i, c=c)].to_numpy(float) for c in "XYZ"] for i in (1, 2, 3)}
    e = {i: np.sqrt(sum(x ** 2 for x in p[i]) + ch.masses[i - 1] ** 2) for i in (1, 2, 3)}
    out = []
    for g in groups:
        p2 = sum(sum(p[i][k] for i in g) ** 2 for k in range(3))
        out.append(np.sqrt(np.maximum(sum(e[i] for i in g) ** 2 - p2, 0.0)))
    return out


def sqdp(df, cfg, ch):
    """(m', theta') com as massas de dois corpos sem DTF e a massa do B do candidato; theta dobrado se o par e identico."""
    m = dict(zip((1, 2, 3), ch.masses))
    a, b, c = ch.sq
    if config.branch_spec(cfg, "two_body_mass", ch.name):
        m_ab, m_ac, mb = (df[k].to_numpy(float) for k in sqdp_columns(cfg, ch))
    else:
        m_ab, m_ac, mb = masses_from_momenta(df, cfg, ch, (a, b), (a, c), (1, 2, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        mp, tp, _ = calculate_kinematics(m_ab ** 2, m_ac ** 2, mb, m[a], m[b], m[c])
    return mp, (np.minimum(tp, 1 - tp) if ch.fold else tp)


def momentum_branches(cfg, ch=None):
    """Momentos dos tracos (X, Y, Z de 1, 2, 3); ch = nome do canal (channels.<CH>.branches por cima de branches)."""
    return [config.branch(cfg, "track_momentum", ch, i=i, c=c) for i in (1, 2, 3) for c in "XYZ"]


def hypotheses(cfg, ch):
    """Hipoteses de massa das reflexoes: os outros canais da familia, com permutacoes entre tracos de mesma carga."""
    pos = {q: [i for i, c in enumerate(ch.charges) if c == q] for q in (+1, -1)}
    out = []
    for name in list(cfg.get("channels") or {}) + list(cfg.get("reflection_sources") or {}):
        spec = cfg["channels"].get(name) or (cfg.get("reflection_sources") or {}).get(name)
        if spec is None or spec.get("family", "hhh") != ch.family:
            continue
        sp_src, q_src = tuple(spec["species"]), tuple(int(q) for q in spec["charges"])
        by_q = {q: [s for s, c in zip(sp_src, q_src) if c == q] for q in (+1, -1)}
        if any(len(by_q[q]) != len(pos[q]) for q in (+1, -1)):
            continue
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


def reflection_keep(df, cfg, ch):
    window = (cfg.get("mva") or {}).get("reflection_veto_mev")
    n = len(df)
    keep = np.ones(n, dtype=bool)
    if not window:
        return keep
    p = {i: [df[config.branch(cfg, "track_momentum", ch.name, i=i, c=c)].to_numpy(float) for c in "XYZ"] for i in (1, 2, 3)}
    p2 = {i: p[i][0] ** 2 + p[i][1] ** 2 + p[i][2] ** 2 for i in (1, 2, 3)}
    tot = [p[1][k] + p[2][k] + p[3][k] for k in range(3)]
    ptot2 = tot[0] ** 2 + tot[1] ** 2 + tot[2] ** 2
    mb = float(cfg["b_mass_mev"])
    for sp in hypotheses(cfg, ch):
        e = sum(np.sqrt(p2[i] + float(cfg["particle_mass_mev"][s]) ** 2) for i, s in enumerate(sp, start=1))
        keep &= np.abs(np.sqrt(np.maximum(e ** 2 - ptot2, 0.0)) - mb) >= float(window)
    return keep
