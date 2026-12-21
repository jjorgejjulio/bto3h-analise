"""Variaveis do BDT (construidas e lidas das ntuplas) e o fold de cada evento."""

import numpy as np
import pandas as pd
import uproot

_POINTING_INPUTS = ([f"B_END_V{a}" for a in "XYZ"] + [f"B_V{a}_OWNPV" for a in "XYZ"]
                    + [f"{p}_P{a}" for p in ("B", "p1", "p2", "p3") for a in "XYZ"])


def _pointing(d):
    """p_T do B em relacao a direcao de voo (PV -> DV) / (ele + soma dos p_T das 3 filhas na mesma direcao)."""
    fx, fy, fz = (d[f"B_END_V{a}"] - d[f"B_V{a}_OWNPV"] for a in "XYZ")
    norm = np.sqrt(fx ** 2 + fy ** 2 + fz ** 2)
    ux, uy, uz = fx / norm, fy / norm, fz / norm

    def pt_along(p):
        px, py, pz = (d[f"{p}_P{a}"] for a in "XYZ")
        return np.sqrt((py * uz - pz * uy) ** 2 + (pz * ux - px * uz) ** 2 + (px * uy - py * ux) ** 2)

    pt_b = pt_along("B")
    return pt_b / (pt_b + sum(pt_along(f"p{i}") for i in (1, 2, 3)))


ENGINEERED = {
    "LOG_FDCHI2": (["B_FDCHI2_OWNPV"], lambda d: np.log10(np.maximum(d["B_FDCHI2_OWNPV"], 1e-3))),
    "LOG_MIN_IPCHI2": ([f"p{i}_IPCHI2_OWNPV" for i in (1, 2, 3)],
                       lambda d: np.log10(np.maximum(np.minimum.reduce([d[f"p{i}_IPCHI2_OWNPV"] for i in (1, 2, 3)]), 1e-3))),
    "MIN_PT": ([f"p{i}_PT" for i in (1, 2, 3)], lambda d: np.minimum.reduce([d[f"p{i}_PT"] for i in (1, 2, 3)])),
    "MAX_GHOST": ([f"p{i}_TRGHOSTPROB" for i in (1, 2, 3)],
                  lambda d: np.maximum.reduce([d[f"p{i}_TRGHOSTPROB"] for i in (1, 2, 3)])),
    "Pointing_PT": (_POINTING_INPUTS, _pointing),
    "LOG_1M_DIRA": (["B_DIRA_OWNPV"], lambda d: np.log10(np.clip(1.0 - d["B_DIRA_OWNPV"], 1e-12, None))),
}


def required_branches(features, extra=()):
    raw = []
    for n in features:
        raw += ENGINEERED[n][0] if n in ENGINEERED else [n]
    return list(dict.fromkeys(raw + [b for b in extra if b]))


def add_engineered(df, features):
    for n in features:
        if n in ENGINEERED:
            df[n] = ENGINEERED[n][1](df)
    return df


def fold_of(eventnumber, k):
    """fold = EVENTNUMBER % k (deterministico)."""
    return np.mod(np.asarray(eventnumber).astype(np.int64).astype(np.uint64), np.uint64(k)).astype(np.int64)


def iterate(files, tree, branches, step_size="200 MB"):
    """(indice do arquivo, DataFrame do pedaco), arquivo por arquivo, na ordem das linhas."""
    for i, path in enumerate(files):
        with uproot.open(path) as f:
            t = f[tree]
            missing = [b for b in branches if b not in t.keys()]
            if missing:
                raise KeyError(f"{path}: branches ausentes {missing}")
            for arrs in t.iterate(branches, library="np", step_size=step_size):
                yield i, pd.DataFrame({b: np.asarray(arrs[b], dtype=float) if b != "EVENTNUMBER" else arrs[b]
                                       for b in branches})


def load(files, tree, features, extra=(), keep=None):
    """features (com as construidas) + extras de todos os arquivos; keep(df) -> mascara aplicada em cada pedaco."""
    branches = required_branches(features, extra)
    parts = []
    for _, df in iterate(files, tree, branches):
        if keep is not None:
            df = df[keep(df)]
        parts.append(add_engineered(df, features)[list(dict.fromkeys(list(features) + [b for b in extra if b]))])
    return pd.concat(parts, ignore_index=True)
