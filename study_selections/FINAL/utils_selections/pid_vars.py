"""Variaveis de PID por traco, iguais em dado e MC, definidas pela especie do traco no canal (channels.py):

    kaon:  P<i>_PID_KPI = ProbNN_K  * (1 - ProbNN_pi)
    pion:  P<i>_PID_PIK = ProbNN_pi * (1 - ProbNN_K)

Nos canais assimetricos (KPIPI, KPIK) elas sao definidas DEPOIS da escolha do kaon (reconstruction.assign_kaon), entao
P1 e sempre o kaon de mesmo sinal."""

from . import channels as chreg

NAME = {"K": "PID_KPI", "PI": "PID_PIK"}
EXPR = {"K": "p{i}_PROBNN_K * (1.0 - p{i}_PROBNN_PI)", "PI": "p{i}_PROBNN_PI * (1.0 - p{i}_PROBNN_K)"}
TEX = {"K": r"ProbNN$_K$(1$-$ProbNN$_\pi$)", "PI": r"ProbNN$_\pi$(1$-$ProbNN$_K$)"}


def tight_variable(channel, track):
    sp = chreg.get(channel).species[track - 1]
    return f"P{track}_{NAME[sp]}" if sp in NAME else None


def tight_variables(channel):
    """{especie: [variaveis dos tracos dessa especie]} (so K e PI)."""
    out = {}
    for i, sp in enumerate(chreg.get(channel).species, start=1):
        if sp in NAME:
            out.setdefault(sp, []).append(f"P{i}_{NAME[sp]}")
    return out


def derived_definitions(channel):
    """{coluna: expressao} na ordem de definicao."""
    defs = {}
    for i, sp in enumerate(chreg.get(channel).species, start=1):
        if sp in NAME:
            defs[f"P{i}_{NAME[sp]}"] = EXPR[sp].format(i=i)
    return defs


def define_pid_derived(rdf, channel):
    cols = {str(c) for c in rdf.GetColumnNames()}
    for name, expr in derived_definitions(channel).items():
        rdf = rdf.Redefine(name, expr) if name in cols else rdf.Define(name, expr)
    return rdf
