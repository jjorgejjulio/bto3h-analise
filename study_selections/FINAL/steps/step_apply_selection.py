"""Materializa os pontos depois do PID loose a partir dos REGISTROS de selecao efetiva
(RESULTS_<CH>/SELECTION/effective_<etapa>_<CH>.yaml)."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import datetime
import os

import yaml

from utils_selections import branches
from utils_selections import channels as chreg
from utils_selections import datasets, effective_selection
from utils_selections.persist import enable_implicit_mt, snapshot_atomic

TREE = "DecayTree"


def report_path(channel, level, results_root=None, paths_config=None):
    ch = chreg.get(channel).name
    base = results_root if results_root is not None else datasets.results_root(paths_config)
    return os.path.join(base, f"RESULTS_{ch}", "SELECTION", f"apply_{level}_{ch}.yaml")


def apply_level(channel, level, paths_config=None, results_root=None):
    """Grava o ponto `level` (L3, L4 ou uma etapa intermediaria como pid_tight) a partir do anterior."""
    import ROOT

    ch = chreg.get(channel).name
    points = datasets.post_points(ch, paths_config)
    if level == "L4" and "L4" not in [p["name"] for p in points]:
        raise ValueError(f"{ch}: sem etapa de veto em selection.post_pid_loose -- {ch} nao tem L4 "
                         f"(nivel pre-MVA = {datasets.premva_level(ch)})")
    i = datasets.point_index(ch, level, paths_config)
    if i == 0:
        raise ValueError(f"{ch}: o L2 e gravado pela selecao (steps/step_selection.py), nao aqui")
    source, stages = points[i - 1]["name"], points[i]["stages"]
    results_root = results_root if results_root is not None else datasets.results_root(paths_config)
    records = [(st, effective_selection.load(ch, st, results_root, paths_config)) for st in stages]

    enable_implicit_mt(paths_config)
    report = {"channel": ch, "level": level, "input_level": source, "stages": [], "samples": {},
              "written": datetime.datetime.now().isoformat(timespec="seconds")}
    for kind in ("data", "mc"):
        for sample in datasets.input_samples(ch, kind, paths_config):
            src = datasets.point_sample_path(ch, source, kind, sample, results_root, paths_config)
            if not os.path.exists(src):
                raise FileNotFoundError(f"{ch} {level}: entrada {src} nao existe")
            rdf = ROOT.RDataFrame(TREE, src)
            cols_in = sorted(branches.columns(rdf))
            node, n_in = rdf, rdf.Count()
            steps = []
            for st, rec in records:
                expr = rec.get("expression") or ""
                if expr:
                    branches.require(node, branches.identifiers(expr), f"{ch} {level}: registro {st}")
                    node = node.Filter(expr, st)
                steps.append((st, expr, rec.get("source"), node.Count()))
            out = datasets.point_sample_path(ch, level, kind, sample, results_root, paths_config)
            keep = sorted(set(cols_in) | {c for c in branches.columns(node) if c.startswith("B_M") and not c.startswith("_")})
            snapshot_atomic(node, TREE, out, keep)
            n0 = int(n_in.GetValue())
            rows, prev = [], n0
            for st, expr, source_txt, cnt in steps:
                n = int(cnt.GetValue())
                rows.append({"stage": st, "expression": expr, "source": source_txt, "n_before": prev, "n_after": n,
                             "efficiency": (n / prev) if prev else None})
                prev = n
            report["samples"].setdefault(kind, {})[sample or "(unica)"] = {
                "input": src, "output": out, "n_input": n0, "n_output": prev, "stages": rows}
            print(f"[OK] {ch} {level} ({kind}, {sample or 'unica'}): {n0} -> {prev} -> {out}")
        tot_in = sum(r["n_input"] for r in report["samples"][kind].values())
        tot_out = sum(r["n_output"] for r in report["samples"][kind].values())
        report["samples"][kind]["TOTAL"] = {"n_input": tot_in, "n_output": tot_out,
                                            "efficiency": (tot_out / tot_in) if tot_in else None}
    report["stages"] = [{"stage": st, "record": effective_selection.path(ch, st, results_root, paths_config)}
                        for st, _ in records]
    path = report_path(ch, level, results_root, paths_config)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(report, f, default_flow_style=False, sort_keys=False)
    return path


def main():
    p = argparse.ArgumentParser(description="Materializa pid_tight/L3/L4 a partir dos registros de selecao efetiva")
    p.add_argument("--channel", required=True, choices=list(chreg.CHANNEL_ORDER))
    p.add_argument("--level", required=True, help="ponto a gravar: pid_tight, L3 ou L4 (datasets.post_points)")
    p.add_argument("--paths-config", default=None)
    a = p.parse_args()
    print(f"[INFO] relatorio: {apply_level(a.channel, a.level, a.paths_config)}")


if __name__ == "__main__":
    main()
