"""Registro UNICO da selecao EFETIVAMENTE aplicada por cada etapa depois do PID loose (pid_tight, veto)."""

import datetime
import os

import yaml

from . import channels as chreg
from . import datasets

STAGES = ("pid_tight", "veto")


def path(channel, stage, results_root=None, paths_config=None):
    if stage not in STAGES:
        raise ValueError(f"etapa {stage!r} sem registro de selecao efetiva ({STAGES})")
    ch = chreg.get(channel).name
    base = results_root if results_root is not None else datasets.results_root(paths_config)
    return os.path.join(base, f"RESULTS_{ch}", "SELECTION", f"effective_{stage}_{ch}.yaml")


def record(channel, stage, expression, source, details=None, results_root=None, paths_config=None):
    """Grava o registro. expression: string C++ aplicada (vazia = etapa rodou sem corte)."""
    if stage == "veto":
        chreg.assert_veto_allowed(channel, "registro de veto")
    out = path(channel, stage, results_root, paths_config)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    obj = {"channel": chreg.get(channel).name, "stage": stage, "expression": expression or "",
           "source": source, "units": "MeV, MeV/c, MeV/c^2", "written": datetime.datetime.now().isoformat(timespec="seconds"),
           "details": details or {}}
    with open(out, "w") as f:
        yaml.dump(obj, f, default_flow_style=False, sort_keys=False)
    print(f"[INFO] selecao efetiva ({stage}, {obj['channel']}) registrada em {out}")
    return out


def load(channel, stage, results_root=None, paths_config=None):
    p = path(channel, stage, results_root, paths_config)
    if not os.path.exists(p):
        raise FileNotFoundError(f"selecao efetiva da etapa '{stage}' de {chreg.get(channel).name} nao registrada ({p}) "
                                f"-- rode essa etapa antes (ou tire-a de selection.post_pid_loose no paths.yaml)")
    with open(p) as f:
        return yaml.safe_load(f)
