"""O que cada canal EXIGE das arvores de entrada (nomes canonicos), derivado das MESMAS configuracoes que o pipeline
usa -- nenhuma lista escrita a mao."""

import os

import yaml

from . import branches
from . import channels as chreg
from . import datasets, masses, pid_vars, truth
from .cut_expressions import flatten_cuts, required_columns


def derived_columns(channel):
    """Colunas que o pipeline CRIA (so PID derivado; as massas sao as NATIVAS da tupla, nao entram aqui)."""
    return set(pid_vars.derived_definitions(chreg.get(channel).name))


def stage_requirements(channel, paths_config=None):
    """{etapa: [branches da arvore]} -- variaveis 'expr' do YAML entram pelos identificadores."""
    ch = chreg.get(channel)
    made = derived_columns(ch.name)
    out = {}
    for st in datasets.channel_stages(ch.name, paths_config):
        path = datasets.stage_cuts_path(ch.name, st["name"], paths_config)
        with open(path) as f:
            flat = flatten_cuts(yaml.safe_load(f) or {})
        need = [b for b in required_columns(flat) if b not in made]
        out[st["name"]] = need
    return out


def required_branches(channel, kind, paths_config=None):
    """Lista ordenada de branches que a arvore de `kind` (data|mc) do canal precisa ter (massas nativas incluidas)."""
    ch = chreg.get(channel)
    need = list(masses.required_columns(ch.name))
    need += [f"p{i}_P{c}" for i in (1, 2, 3) for c in ("X", "Y", "Z")]      # momentos: Dalitz (vinculo de massa do dado)
    for expr in pid_vars.derived_definitions(ch.name).values():
        need += branches.identifiers(expr)
    for st_need in stage_requirements(ch.name, paths_config).values():
        need += st_need
    if kind == "mc":
        opts = truth.truth_options(datasets.selection_settings(paths_config)["mc_truth"])
        need += branches.identifiers(truth.truth_expression(ch.name, "ordered", **opts))
    return list(dict.fromkeys(need))


def check_columns(channel, kind, columns, paths_config=None):
    """{"missing": [...], "by_stage": {etapa: [faltando]}} para um conjunto de colunas."""
    cols = set(columns)
    missing = [b for b in required_branches(channel, kind, paths_config) if b not in cols]
    by_stage = {st: [b for b in need if b not in cols] for st, need in stage_requirements(channel, paths_config).items()}
    return {"missing": missing, "by_stage": {k: v for k, v in by_stage.items() if v}}


def load_reference_listing(path=None):
    path = path or os.path.join(datasets.FINAL_DIR, "configs", "reference_branches_hhh_data_2025.txt")
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]
