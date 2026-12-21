"""Cut-flow da cadeia INTEIRA a partir dos .root GRAVADOS (um por etapa e por amostra)."""

import os

import yaml

from . import channels as chreg
from . import datasets
from .cutflow import format_table, stage_table

TREE = "DecayTree"


def chain(channel, paths_config=None):
    """[(nome da etapa, ponto gravado ou None)] na ordem do cut-flow (ponto = nivel L2/L3/L4 ou etapa
    intermediaria)."""
    ch = chreg.get(channel).name
    saved = {st for st, _, lvl in datasets.stage_datasets(ch, paths_config) if lvl == "L2"}
    out = [(st["name"], st["name"] if st["name"] in saved else None)
           for st in datasets.channel_stages(ch, paths_config)[:-1]]
    out.append(("pid_loose", "L2"))
    for p in datasets.post_points(ch, paths_config)[1:]:
        out.append((p["stages"][-1], p["name"]))
    return out


def _entries(path, mass_branch=None, sideband_mev=None):
    """(N, N na sideband) -- sideband das eficiencias: m > sideband_mev[0], sem teto (paths.yaml: mass_windows)."""
    import uproot

    with uproot.open(path) as f:
        t = f[TREE]
        n = int(t.num_entries)
        if mass_branch is None:
            return n, None
        m = t[mass_branch].array(library="np")
        return n, int((m > sideband_mev[0]).sum())


def _reported(channel, point, kind, summary, results_root, paths_config):
    """{amostra: N} que o passo que escreveu o ponto registrou (None se o relatorio nao existe)."""
    opts = summary.get("options") or {}
    if point == "L2":
        return {s: r["n_L2"] for s, r in (opts.get("samples", {}).get(kind) or {}).items()}
    if point in (opts.get("stage_datasets") or {}):
        return {s: r["n"] for s, r in opts["stage_datasets"][point].get(kind, {}).items()}
    from steps.step_apply_selection import report_path
    path = report_path(channel, point, results_root, paths_config)
    if not os.path.exists(path):
        return None
    rep = yaml.safe_load(open(path)) or {}
    return {s: r["n_output"] for s, r in (rep.get("samples", {}).get(kind) or {}).items() if s != "TOTAL"}


def build(channel, paths_config=None, results_root=None, sideband=True):
    """{"channel", "tables": {mc|data|data_sideband: linhas de stage_table}, "per_sample": ...}."""
    from .common import resolve_mass_branch_data

    ch = chreg.get(channel).name
    results_root = results_root if results_root is not None else datasets.results_root(paths_config)
    pc = datasets.paths_file(paths_config)
    mass = resolve_mass_branch_data(ch, None, pc) if sideband else None
    sb_mev = datasets.mass_windows(pc, ch)["sideband"] if sideband else None

    summary_path = datasets.selection_summary_path(ch, results_root, paths_config)
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"cutflow {ch}: {summary_path} nao existe (rode a selecao)")
    summary = yaml.safe_load(open(summary_path)) or {}
    lc = summary.get("level_counts") or {}
    base = summary.get("cumulative_reference")

    kinds = ["mc", "data"] + (["data_sideband"] if sideband else [])
    stages = {k: [{"name": "input", "n": lc.get("input", {}).get(k)}] for k in kinds}
    stages["mc"].append({"name": "mc_truth", "n": lc.get("mc_truth", {}).get("mc")})
    per_sample, problems = {k: {} for k in kinds}, []
    for name, point in chain(ch, paths_config):
        if point is None:
            for k in kinds:
                stages[k].append({"name": name, "label": f"{name} *", "n": lc.get(name, {}).get(k)})
                per_sample[k][name] = None
            continue
        label = name if point not in datasets.LEVELS else f"{name} ({point})"
        for kind in ("mc", "data"):
            per, per_sb = {}, {}
            for sample in datasets.input_samples(ch, kind, paths_config):
                path = datasets.point_sample_path(ch, point, kind, sample, results_root, paths_config)
                if not os.path.exists(path):
                    raise FileNotFoundError(f"cutflow {ch}: {path} nao existe (etapa {name})")
                per[sample or "(unica)"], per_sb[sample or "(unica)"] = _entries(
                    path, mass if kind == "data" else None, sb_mev)
            rep = _reported(ch, point, kind, summary, results_root, paths_config)
            if rep is not None and rep != per:
                problems.append(f"{name} ({kind}): arquivos {per} != relatorio {rep}")
            for k, counts in [(kind, per)] + ([("data_sideband", per_sb)] if kind == "data" and sideband else []):
                stages[k].append({"name": name, "label": label, "n": sum(counts.values())})
                per_sample[k][name] = counts
    if problems:
        raise RuntimeError(f"cutflow {ch}: contagens dos arquivos diferem dos relatorios (arquivo de outra "
                           f"rodada?):\n  " + "\n  ".join(problems))
    return {"channel": ch, "units": {"mass": "MeV/c^2"}, "cumulative_reference": base,
            "sideband_selection": f"{mass} > {sb_mev[0]:.0f} MeV" if sideband else None,
            "tables": {k: stage_table(v, base=base) for k, v in stages.items()},
            "per_sample": per_sample}


def output_path(channel, results_root=None, paths_config=None):
    ch = chreg.get(channel).name
    base = results_root if results_root is not None else datasets.results_root(paths_config)
    return os.path.join(base, f"RESULTS_{ch}", "SELECTION", f"cutflow_{ch}.yaml")


def write(channel, paths_config=None, results_root=None, sideband=True):
    res = build(channel, paths_config, results_root, sideband)
    path = output_path(channel, results_root, paths_config)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(res, f, sort_keys=False)
    return res, path


def text(res):
    titles = {"mc": "MC (truth matched)", "data": "dado", "data_sideband": f"dado, sideband ({res['sideband_selection']})"}
    out = []
    for k, rows in res["tables"].items():
        out += format_table(rows, f"CUT-FLOW {res['channel']} -- {titles[k]}, amostras somadas "
                                  f"(acumulada desde {res['cumulative_reference']})") + [""]
    if any(v is None for d in res["per_sample"].values() for v in d.values()):
        out.append("* etapa sem .root gravado (save: false): contagem do selection_summary, sem separacao por amostra")
    return "\n".join(out)
