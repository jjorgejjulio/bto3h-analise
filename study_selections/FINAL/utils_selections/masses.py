"""Massas invariantes: os nomes das branches NATIVAS da tupla. As de 3 corpos sao usadas como vem; as de 2 corpos
sao refeitas dos momentos com o mesmo nome (reconstruction.recompute_two_body).

A tupla ja traz, para as 3 combinacoes de tracos e para cada hipotese de especie (K / pi) de cada traco:

    3 corpos   B_M_<s1><s2><s3>      B_M_KKK  B_M_KKpi  B_M_KpiK  B_M_Kpipi  B_M_piKK  B_M_piKpi  B_M_pipiK  B_M_pipipi
    2 corpos   B_M12_<s1><s2>        B_M12_KK  B_M12_Kpi  B_M12_piK  B_M12_pipi      (idem B_M13_*, B_M23_*)

<si> e a especie assumida para o traco i (p1, p2 mesmo sinal do B; p3 sinal oposto): K, pi (ou p, proton).
A ordem do nome e a ordem dos tracos na tupla (B_M_Kpipi = K em p1, pi em p2, pi em p3). Tudo em MeV/c^2.

Cada canal usa a massa da PROPRIA hipotese (KKK -> B_M_KKK, KPIPI -> B_M_Kpipi, KPIK -> B_M_KpiK, PIPIPI ->
B_M_pipipi) e as outras sao as hipoteses de peaking/misID (ex.: no KPIPI, B_M_piKpi = p1 <-> p2 trocados).
Este modulo e a UNICA fonte desses nomes: converte (especies) <-> (nome da branch) e lista o que cada canal exige.
Os canais PPK/PPPI (arvore pph, desligados) seguem a mesma regra (B_M_ppK, B_M_pppi); os nomes reais dessas
branches ainda nao foram conferidos.
"""

import re

from . import channels as chreg

TOKEN = {"K": "K", "PI": "pi", "P": "p"}
SPECIES = {v: k for k, v in TOKEN.items()}
PAIRS = {"12": (1, 2), "13": (1, 3), "23": (2, 3)}

_TOKEN_RE = re.compile(r"pi|K|p")
_NAME_RE = re.compile(r"^B_M(?P<pair>12|13|23)?_(?P<tokens>(?:pi|K|p)+)$")
_LEGACY_RE = re.compile(r"^(?:PI|K|P)+$")
_LEGACY_TOKEN_RE = re.compile(r"PI|K|P")


def species_tuple(label):
    """'Kpipi' / 'KPIPI' / ('K','PI','PI') -> ('K','PI','PI')."""
    if isinstance(label, (tuple, list)):
        out = tuple(str(s).upper() for s in label)
    else:
        label = str(label)
        if _LEGACY_RE.match(label):
            toks = _LEGACY_TOKEN_RE.findall(label)
            out = tuple(toks)
            if "".join(toks) != label:
                raise ValueError(f"hipotese {label!r} invalida")
        else:
            toks = _TOKEN_RE.findall(label)
            if "".join(toks) != label:
                raise ValueError(f"hipotese {label!r} invalida (use K, pi, p -- ex.: Kpipi)")
            out = tuple(SPECIES[t] for t in toks)
    bad = [s for s in out if s not in TOKEN]
    if bad:
        raise ValueError(f"especie desconhecida em {label!r}: {bad} (validas: {sorted(TOKEN)})")
    return out


def tokens(species):
    return "".join(TOKEN[s] for s in species_tuple(species))


def three_body(species):
    """('K','PI','PI') -> 'B_M_Kpipi'."""
    sp = species_tuple(species)
    if len(sp) != 3:
        raise ValueError(f"massa de 3 corpos pede 3 especies (veio {sp})")
    return f"B_M_{tokens(sp)}"


def two_body(pair, species):
    """((1,3), ('PI','K')) -> 'B_M13_piK' (especie do traco 1, depois a do traco 3)."""
    i, j = sorted(int(k) for k in pair)
    sp = species_tuple(species)
    if len(sp) != 2:
        raise ValueError(f"massa de 2 corpos pede 2 especies (veio {sp})")
    return f"B_M{i}{j}_{tokens(sp)}"


def parse(name):
    """Nome nativo -> {"pair": None (3 corpos) ou (i, j), "species": especies na ordem dos tracos}. Erro se nao for."""
    m = _NAME_RE.match(str(name))
    if not m:
        raise ValueError(f"{name!r} nao e uma massa nativa B_M_<s1><s2><s3> ou B_M<ij>_<si><sj> (s = K, pi, p)")
    species = species_tuple(m.group("tokens"))
    pair = PAIRS[m.group("pair")] if m.group("pair") else None
    if len(species) != (3 if pair is None else 2):
        raise ValueError(f"{name!r}: numero de especies errado para {'3' if pair is None else '2'} corpos")
    return {"pair": pair, "species": species}


def is_native(name):
    return _NAME_RE.match(str(name)) is not None


def swap12_partner(name):
    """A MESMA massa com p1 <-> p2 trocados (nome nativo): B_M_Kpipi -> B_M_piKpi, B_M12_Kpi -> B_M12_piK,
    B_M13_Kpi -> B_M23_Kpi, B_M23_pipi -> B_M13_pipi. Usado pelo conserto da ordem do MC (reconstruction)."""
    info = parse(name)
    sp = info["species"]
    if info["pair"] is None:
        return three_body((sp[1], sp[0], sp[2]))
    if info["pair"] == (1, 2):
        return two_body((1, 2), (sp[1], sp[0]))
    return two_body((2, 3) if info["pair"] == (1, 3) else (1, 3), sp)


def channel_mass(channel):
    """Massa do B na hipotese do canal (MeV): KKK -> B_M_KKK, KPIPI -> B_M_Kpipi, ..."""
    return three_body(chreg.get(channel).species)


def channel_pair_mass(channel, pair):
    """Massa de dois corpos, na hipotese do canal, do par de tracos `pair`: KPIPI, (2, 3) -> B_M23_pipi."""
    sp = chreg.get(channel).species
    i, j = sorted(pair)
    return two_body((i, j), (sp[i - 1], sp[j - 1]))


def channel_columns(channel):
    """{"m", "m12", "m13", "m23"} do canal (o que o Dalitz le)."""
    return {"m": channel_mass(channel), **{f"m{k}": channel_pair_mass(channel, p) for k, p in PAIRS.items()}}


def variable_info(var, channel):
    """Massa de dois corpos de um canal -> {"pair", "pair_species", "hyp"}: hyp = as 3 especies do canal com as do par
    trocadas pelas da variavel (B_M13_piK no KKK -> hyp = (PI, K, K))."""
    ch = chreg.get(channel)
    info = parse(var)
    if info["pair"] is None:
        raise ValueError(f"{var!r} e massa de 3 corpos, esperava dois corpos (B_M<ij>_<si><sj>)")
    hyp = list(ch.species)
    for k, s in zip(info["pair"], info["species"]):
        hyp[k - 1] = s
    return {"pair": info["pair"], "pair_species": info["species"], "hyp": tuple(hyp)}


def all_three_body(families=("K", "PI")):
    """As 8 massas de 3 corpos K/pi da tupla hhh."""
    import itertools
    return [three_body(sp) for sp in itertools.product(families, repeat=3)]


def all_two_body(families=("K", "PI")):
    """As 12 massas de 2 corpos K/pi da tupla hhh (3 pares x 4 hipoteses)."""
    import itertools
    return [two_body(p, sp) for p in PAIRS.values() for sp in itertools.product(families, repeat=2)]


def required_columns(channel):
    """Branches de massa que o canal exige da tupla: as da propria hipotese (3 corpos e os 3 pares) e as 3-corpos das
    reflexoes (reflections.hypotheses). Os vetos de D0 acrescentam as de 2 corpos que cada veto_<CH>.yaml lista."""
    from . import reflections

    ch = chreg.get(channel)
    cols = list(channel_columns(ch.name).values())
    cols += [three_body(sp) for sp in reflections.hypotheses(ch.name)]
    return list(dict.fromkeys(cols))
