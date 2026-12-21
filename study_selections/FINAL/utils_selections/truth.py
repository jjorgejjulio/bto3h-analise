"""Truth matching do MC pelos branches de VERDADE (p{i}_TRUEID, B_TRUEID) -- nunca pela hipotese reconstruida
(p{i}_PARTICLE_ID / p{i}_ID, que nas tuplas Run 3 e sempre a hipotese da arvore."""

import numpy as np

from . import channels as chreg


def _conditions(channel, mode, require_b_trueid, check_charge_sign, require_bkgcat_zero, require_track_trueid=True):
    """Lista de condicoes (AND). Cada uma: ("abs_in", branch, valores) | ("or", [[cond...], ...]) | ("sign", branch,
    +1/-1) | ("eq", branch, valor)."""
    ch = chreg.get(channel)
    if mode not in ("ordered", "physical"):
        raise ValueError(f"truth mode {mode!r} invalido (ordered | physical)")
    s1, s2, s3 = (chreg.PDG_ID[s] for s in ch.species)
    conds = []
    if require_b_trueid:
        conds.append(("abs_eq", "B_TRUEID", chreg.B_PLUS_PDG_ID))
    if not require_track_trueid:
        pass
    elif mode == "physical" and ch.same_sign_ambiguous_pair == (1, 2) and s1 != s2:
        conds.append(("or", [[("abs_eq", "p1_TRUEID", s1), ("abs_eq", "p2_TRUEID", s2)],
                             [("abs_eq", "p1_TRUEID", s2), ("abs_eq", "p2_TRUEID", s1)]]))
        conds.append(("abs_eq", "p3_TRUEID", s3))
    else:
        conds += [("abs_eq", "p1_TRUEID", s1), ("abs_eq", "p2_TRUEID", s2), ("abs_eq", "p3_TRUEID", s3)]
    if check_charge_sign and require_track_trueid:
        conds += [("sign", f"p{i}_TRUEID", q) for i, q in enumerate(ch.charges, start=1)]
    if require_bkgcat_zero:
        conds.append(("eq", "B_BKGCAT", 0))
    if not conds:
        raise ValueError(f"truth matching de {channel} sem nenhuma condicao (selection.mc_truth em configs/paths.yaml): "
                         f"ligue require_track_trueid, require_bkgcat_zero ou require_b_trueid")
    return conds


def _cpp(c):
    kind = c[0]
    if kind == "abs_eq":
        return f"(abs({c[1]}) == {c[2]})"
    if kind == "eq":
        return f"({c[1]} == {c[2]})"
    if kind == "sign":
        return f"({c[1]} * B_TRUEID {'>' if c[2] > 0 else '<'} 0)"
    if kind == "or":
        return "(" + " || ".join("(" + " && ".join(_cpp(x) for x in alt) + ")" for alt in c[1]) + ")"
    raise ValueError(kind)


def _np(c, a):
    kind = c[0]
    if kind == "abs_eq":
        return np.abs(np.asarray(a[c[1]])) == c[2]
    if kind == "eq":
        return np.asarray(a[c[1]]) == c[2]
    if kind == "sign":
        prod = np.asarray(a[c[1]], dtype=float) * np.asarray(a["B_TRUEID"], dtype=float)
        return prod > 0 if c[2] > 0 else prod < 0
    if kind == "or":
        out = None
        for alt in c[1]:
            m = np.logical_and.reduce([_np(x, a) for x in alt])
            out = m if out is None else (out | m)
        return out
    raise ValueError(kind)


def truth_expression(channel, mode="ordered", require_b_trueid=True, check_charge_sign=False,
                     require_bkgcat_zero=False, require_track_trueid=True):
    """Expressao C++ (RDataFrame) do truth matching."""
    return " && ".join(_cpp(c) for c in _conditions(channel, mode, require_b_trueid, check_charge_sign,
                                                     require_bkgcat_zero, require_track_trueid))


def truth_mask(arrays, channel, mode="ordered", require_b_trueid=True, check_charge_sign=False,
               require_bkgcat_zero=False, require_track_trueid=True):
    """Mesmo truth matching avaliado em numpy ({branch: array})."""
    conds = _conditions(channel, mode, require_b_trueid, check_charge_sign, require_bkgcat_zero, require_track_trueid)
    return np.logical_and.reduce([_np(c, arrays) for c in conds])


def truth_branches(check_bkgcat=False):
    out = ["B_TRUEID", "p1_TRUEID", "p2_TRUEID", "p3_TRUEID"]
    return out + (["B_BKGCAT"] if check_bkgcat else [])


def truth_options(paths_settings_mc_truth):
    """Opcoes de configs/paths.yaml (selection.mc_truth) -> kwargs de truth_expression."""
    o = dict(paths_settings_mc_truth or {})
    return {"require_b_trueid": bool(o.get("require_b_trueid", True)),
            "check_charge_sign": bool(o.get("check_charge_sign", False)),
            "require_bkgcat_zero": bool(o.get("require_bkgcat_zero", False)),
            "require_track_trueid": bool(o.get("require_track_trueid", True))}
