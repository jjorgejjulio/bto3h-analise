"""Variaveis construidas (definidas no bloco engineered do config.yaml)."""

import numpy as np

AXES = "XYZ"


def _pointing(df, spec):
    fx, fy, fz = (df[spec["end_vertex"].format(c=a)].to_numpy(float) - df[spec["pv"].format(c=a)].to_numpy(float)
                  for a in AXES)
    norm = np.sqrt(fx ** 2 + fy ** 2 + fz ** 2)
    ux, uy, uz = fx / norm, fy / norm, fz / norm

    def pt_along(template, **kw):
        px, py, pz = (df[template.format(c=a, **kw)].to_numpy(float) for a in AXES)
        return np.sqrt((py * uz - pz * uy) ** 2 + (pz * ux - px * uz) ** 2 + (px * uy - py * ux) ** 2)

    pt_b = pt_along(spec["b_momentum"])
    return pt_b / (pt_b + sum(pt_along(spec["track_momentum"], i=i) for i in (1, 2, 3)))


def _stack(df, names):
    return np.vstack([df[n].to_numpy(float) for n in names]).T


def _fd_rho(df, spec):
    """Distancia de voo do B no plano transverso (mm): do vertice primario ao vertice de decaimento."""
    dx, dy = (df[spec["end_vertex"].format(c=a)].to_numpy(float) - df[spec["pv"].format(c=a)].to_numpy(float)
              for a in "XY")
    return np.hypot(dx, dy)


KINDS = {
    "fd_rho": _fd_rho,
    "pointing_pt": _pointing,
    "sum": lambda df, spec: _stack(df, spec["branches"]).sum(axis=1),
    "min": lambda df, spec: _stack(df, spec["branches"]).min(axis=1),
    "max": lambda df, spec: _stack(df, spec["branches"]).max(axis=1),
    "scale": lambda df, spec: df[spec["branch"]].to_numpy(float) * float(spec["factor"]),
}


def needs(spec):
    if spec["kind"] == "pointing_pt":
        out = [spec["end_vertex"].format(c=a) for a in AXES] + [spec["pv"].format(c=a) for a in AXES]
        out += [spec["b_momentum"].format(c=a) for a in AXES]
        out += [spec["track_momentum"].format(c=a, i=i) for i in (1, 2, 3) for a in AXES]
        return out
    if spec["kind"] == "fd_rho":
        return [spec["end_vertex"].format(c=a) for a in "XY"] + [spec["pv"].format(c=a) for a in "XY"]
    if spec["kind"] == "scale":
        return [spec["branch"]]
    return list(spec["branches"])


def raw_branches(cfg, names):
    eng = cfg.get("engineered") or {}
    out = []
    for n in names:
        out += needs(eng[n]) if n in eng else [n]
    return list(dict.fromkeys(out))


def add(cfg, df, names):
    eng = cfg.get("engineered") or {}
    for n in names:
        if n in eng:
            df[n] = KINDS[eng[n]["kind"]](df, eng[n])
    return df


def transform(x, how):
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if how == "log10":
            return np.where(x > 0, np.log10(x), np.nan)
        if how == "1m_log10":
            return np.where(1 - x > 0, np.log10(1 - x), np.nan)
        if how == "gev":
            return x / 1000.0
    return x
