"""Resumo final de um canal: todos os cortes aplicados, na ordem (cortes basicos, etapas da selecao do paths.yaml, PID
tight e veto do D0), com o nome real das branches, a eficiencia de cada um (MC de sinal, sideband do dado e dado) e a
tabela acumulada por etapa. Grava RESULTS_<CH>/FINAL_SUMMARY/final_{cuts,efficiencies,summary}_<CH>.yaml; o tabelao
(steps/step7_final_mass_plots.py --eff-table) le daqui."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os
import re

import numpy as np
import pandas as pd
import yaml

from utils_selections import datasets, effective_selection, parallel, veto_config, veto_uniform
from utils_selections.common import resolve_mass_branch_data, resolve_sideband_cut_mev, results_dir
from utils_selections.cut_expressions import (applied_expression, expression_variables, flatten_cuts,
                                              split_top_level, tidy_expression)
from utils_selections.cutflow import format_table, stage_table

REFERENCE_STAGES = ("basesel", "base_sel", "mc_truth")
STAGE_KEYS = {"vertex_kinematics": "V_K", "pid_loose": "PID_LOOSE"}
POST_SECTIONS = ("PID_TIGHT", "VETO")
IDENT = re.compile(r"\b[A-Za-z_]\w*\b")
TREE = "DecayTree"


def _load_yaml(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def selection_sections(paths_config=None):
    """[(secao, pasta, etapa)] das etapas da selecao, na ordem do paths.yaml (secao = sufixo dos eff_<CH>_<secao>)."""
    return [(st["name"] if st["folder"] == "base_sel" else st["folder"], st["folder"], st["name"])
            for st in datasets.selection_settings(paths_config)["stages"]]


def _cut_entry(name, expr):
    if not expr:
        return {"cut": None}
    out = {"cut": expr}
    variables = expression_variables(expr)
    if variables != [name]:
        out["variables"] = variables
    return out


def collect_cuts(channel, results_root, paths_config=None):
    """({secao: {corte: {"cut"}}}, {secao: {corte: metricas}}) da selecao, na ordem em que os cortes sao aplicados."""
    ch = channel.upper()
    base = results_dir(ch, results_root)
    cuts, effs = {}, {}
    bs = _load_yaml(os.path.join(base, "base_sel", f"base_sel_summary_{ch}.yaml"))
    if bs:
        cuts["base_sel"], effs["base_sel"] = {}, {}
        for kind in ("data", "mc"):
            for rec in (bs.get(kind) or {}).get("cuts", []):
                cuts["base_sel"][f"{kind}_{rec['label']}"] = {"cut": rec["cut"]}
                effs["base_sel"][f"{kind}_{rec['label']}"] = rec
    for section, folder, stage in selection_sections(paths_config):
        if stage not in [s["name"] for s in datasets.channel_stages(ch, paths_config)]:
            continue
        names = [f"eff_{ch}_{section}.yaml"] + ([f"loose_sel_{ch}.yaml"] if stage == "loose_sel" else [])
        rep = next((r for r in (_load_yaml(os.path.join(base, folder, n)) for n in names) if r), None)
        if not rep:
            continue
        try:
            path = datasets.stage_cuts_path(ch, stage, paths_config)
            flat = flatten_cuts(_load_yaml(path if os.path.isabs(path) or os.path.exists(path)
                                           else os.path.join(datasets.FINAL_DIR, path)))
        except KeyError:
            flat = {}
        cuts[section], effs[section] = {}, {}
        for var, entry in rep.items():
            if not (isinstance(entry, dict) and "cut" in entry):
                continue
            expr = entry.get("expression")
            if not expr:
                cut = str(entry.get("cut", ""))
                expr = applied_expression(var, flat.get(var, {}), cut, {var} | set(expression_variables(cut))) if cut else None
            entry["expression"] = tidy_expression(expr) if expr else None
            cuts[section][var] = _cut_entry(var, entry["expression"])
            effs[section][var] = entry
    return cuts, effs


def pid_tight_items(channel, results_root, paths_config=None):
    """Os termos do corte de PID tight (um por traco), na ordem do registro."""
    expr = effective_selection.load(channel, "pid_tight", results_root, paths_config)["expression"] or ""
    out = []
    for term in split_top_level(expr, "&&"):
        term = tidy_expression(term)
        out.append({"name": IDENT.findall(term)[0], "query": term})
    return out


def veto_items(channel, results_root):
    eff = _load_yaml(os.path.join(results_dir(channel, results_root, "VETO"), f"veto_effective_{channel.upper()}.yaml"))
    windows = veto_config.applied_windows(eff)
    out = []
    for e in eff.get("entries") or []:
        lo, hi = windows[e["variable"]]
        out.append({"name": e["variable"], "query": veto_uniform.window_term(e["variable"], lo, hi)[1:-1],
                    "extra": {"class": e.get("class"), "window_mev": [lo, hi], "bridge": e.get("bridge"),
                              "source": e.get("source")}})
    return out


def _read(channel, level, kind, cols, results_root, paths_config):
    files = datasets.dataset_files(channel, level, kind, results_root, paths_config)
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"{channel} {level} ({kind}): faltam {missing}")
    return pd.DataFrame(parallel.read(files, cols, TREE))


def _mask(df, expr):
    q = "(" + expr.replace("&&", ") & (").replace("||", ") | (") + ")"
    return np.asarray(df.eval(q, engine="python"), bool)


def sequential(items, frames):
    """Eficiencia de cada corte sozinho (pass/total) e acumulada dentro da etapa (acc/total), em MC, sideband e dado."""
    acc = {k: np.ones(len(df), bool) for k, df in frames.items()}
    out = {}
    for it in items:
        row = {}
        for k, df in frames.items():
            m = _mask(df, it["query"])
            acc[k] &= m
            n = len(df)
            row.update({f"n_total_{k}": int(n), f"n_pass_{k}": int(m.sum()), f"n_acc_{k}": int(acc[k].sum())})
        row.update({"eff_mc": row["n_pass_mc"] / max(row["n_total_mc"], 1), "eff_sb": row["n_pass_sb"] / max(row["n_total_sb"], 1),
                    "acc_mc": row["n_acc_mc"] / max(row["n_total_mc"], 1), "acc_sb": row["n_acc_sb"] / max(row["n_total_sb"], 1)})
        out[it["name"]] = {"cut": it["query"], "expression": it["query"], **row, **it.get("extra", {})}
    return out


def post_stage(channel, level, items, mass, sb_lo, results_root, paths_config):
    cols = list(dict.fromkeys([mass] + [c for it in items for c in IDENT.findall(it["query"])]))
    mc = _read(channel, level, "mc", cols, results_root, paths_config)
    dt = _read(channel, level, "data", cols, results_root, paths_config)
    frames = {"mc": mc, "sb": dt[dt[mass] > sb_lo].reset_index(drop=True), "dt": dt}
    return sequential(items, frames)


def _final_counts(effs):
    last = list(effs.values())[-1]
    return {"mc": last["n_acc_mc"], "data": last["n_acc_dt"], "data_sideband": last["n_acc_sb"]}


def run_step6(channel, level, results_root=".", paths_config=None):
    ch = channel.upper()
    summary = _load_yaml(datasets.selection_summary_path(ch, results_root, paths_config))
    if not summary:
        raise FileNotFoundError(f"{datasets.selection_summary_path(ch, results_root, paths_config)} nao existe -- "
                                f"rode a selecao antes")
    mass = resolve_mass_branch_data(ch, None, paths_config)
    sb_lo = resolve_sideband_cut_mev(None, paths_config, ch)
    cuts, effs = collect_cuts(ch, results_root, paths_config)

    counts = summary.get("level_counts") or {}
    order = [s for s in (summary.get("stages") or []) if s in counts]
    base_name = next((s for s in REFERENCE_STAGES if s in order), None)
    if base_name:
        order = order[order.index(base_name):]
    stage_counts = [("start" if s == base_name else STAGE_KEYS.get(s, s), counts[s]) for s in order]

    posts = [("PID_TIGHT", "L2", lambda: pid_tight_items(ch, results_root, paths_config))]
    if level == "L4":
        posts.append(("VETO", "L3", lambda: veto_items(ch, results_root)))
    if level in ("L3", "L4"):
        for section, src_level, items_fn in posts:
            items = items_fn()
            if not items:
                continue
            effs[section] = post_stage(ch, src_level, items, mass, sb_lo, results_root, paths_config)
            cuts[section] = {n: _cut_entry(n, e["expression"]) | ({"window_mev": e["window_mev"]} if "window_mev" in e else {})
                             for n, e in effs[section].items()}
            stage_counts.append((section, _final_counts(effs[section])))

    cumulative = {"reference": f"start ({base_name or 'entrada'}: entrada da selecao)",
                  "definition": "cumulative_efficiency = N_after / N_start"}
    for kind in ("mc", "data", "data_sideband"):
        cumulative[kind] = stage_table([{"name": n, "n": c.get(kind)} for n, c in stage_counts], base="start")
        print("\n".join(format_table(cumulative[kind], f"[STEP6] {ch} -- {kind} (acumulada desde o inicio)")))

    n0_mc, n0_sb = int(stage_counts[0][1]["mc"]), int(stage_counts[0][1]["data_sideband"])
    for section in [s for s, _, _ in selection_sections(paths_config)] + list(POST_SECTIONS):
        for e in (effs.get(section) or {}).values():
            if isinstance(e, dict) and "n_acc_mc" in e and "n_acc_sb" in e:
                e["cumulative_eff_mc"] = e["n_acc_mc"] / n0_mc if n0_mc else 0.0
                e["cumulative_eff_sb"] = e["n_acc_sb"] / n0_sb if n0_sb else 0.0
    total = {"eff_total_mc": cumulative["mc"][-1]["cumulative_efficiency"],
             "eff_total_sb": cumulative["data_sideband"][-1]["cumulative_efficiency"],
             "n_base_mc": n0_mc, "n_final_mc": int(stage_counts[-1][1]["mc"]),
             "n_base_sb": n0_sb, "n_final_sb": int(stage_counts[-1][1]["data_sideband"])}
    effs = {"CUMULATIVE": cumulative, **effs, "TOTAL": total}

    fields = ("expression", "cut", "eff_mc", "eff_sb", "acc_mc", "acc_sb", "cumulative_eff_mc", "cumulative_eff_sb")
    cut_table = {sec: {n: {k: e[k] for k in fields if k in e} for n, e in rows.items() if isinstance(e, dict) and "eff_mc" in e}
                 for sec, rows in effs.items() if sec not in ("CUMULATIVE", "TOTAL", "base_sel")}
    out_dir = results_dir(ch, results_root, "FINAL_SUMMARY")
    paths = {k: os.path.join(out_dir, f"final_{k}_{ch}.yaml") for k in ("cuts", "efficiencies", "summary")}
    with open(paths["cuts"], "w") as f:
        yaml.safe_dump(cuts, f, sort_keys=False, width=1000)
    with open(paths["efficiencies"], "w") as f:
        yaml.safe_dump(effs, f, sort_keys=False, width=1000)
    with open(paths["summary"], "w") as f:
        yaml.safe_dump({"channel": ch, "level": level, "reference": "start = entrada da selecao (1.000)",
                        **{kind: {r["stage"]: {"n": r["n_after"], "cumulative_efficiency": r["cumulative_efficiency"]}
                                  for r in cumulative[kind]} for kind in ("mc", "data_sideband")},
                        "cut_efficiencies": {k: v for k, v in cut_table.items() if v}}, f, sort_keys=False, width=1000)
    print(f"[STEP6] {ch}: eficiencia total MC {total['eff_total_mc']:.2%} | sideband {total['eff_total_sb']:.2%}")
    return paths


def main():
    p = argparse.ArgumentParser(description="Resumo final de um canal (cortes + eficiencias)")
    p.add_argument("--channel", required=True)
    p.add_argument("--level", choices=("L2", "L3", "L4"), required=True)
    p.add_argument("--paths-config", default="configs/paths.yaml")
    a = p.parse_args()
    run_step6(a.channel, a.level, datasets.results_root(a.paths_config), a.paths_config)


if __name__ == "__main__":
    main()
