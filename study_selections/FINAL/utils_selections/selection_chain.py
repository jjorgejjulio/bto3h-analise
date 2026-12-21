"""SELECAO ACUMULADA em UMA passada:"""

import glob
import itertools
import os

import yaml

from . import branches
from . import channels as chreg
from . import datasets
from .base_selection import cut_records
from .common import resolve_mass_branch_data, resolve_sideband_cut_mev, results_dir
from .cut_expressions import define_derived, flatten_cuts, required_columns, run3_expression
from .cutflow import format_table, stage_table
from .efficiency_analyzer import EfficiencyAnalyzer, sideband_expression
from .persist import enable_implicit_mt, snapshot_atomic, snapshot_options, verify_root
from .reconstruction import open_input, output_columns, reconstruct
from .truth import truth_expression, truth_options

MASS_TMP = "_mass_stage_tmp"
REFERENCE = "mc_truth"
OUTPUT_LEVEL = "L2"
OUTPUT_TREE = "DecayTree"
_HIST_IDS = itertools.count()


def _dump_yaml(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(obj, f, default_flow_style=False, sort_keys=False)
    return path


def load_stage_cuts(channel, stage, paths_config=None):
    """(flat_cuts, caminho do YAML) de uma etapa de selection.stages para o canal."""
    path = datasets.stage_cuts_path(channel, stage["name"], paths_config)
    if not os.path.exists(path):
        raise FileNotFoundError(f"etapa '{stage['name']}' do canal {channel}: {path} nao existe")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    flat = flatten_cuts(cfg)
    if not flat:
        raise ValueError(f"{path}: nenhum bloco com 'cuts'")
    return flat, path


def stage_suffix(stage):
    """Nome dos relatorios: V_K/PID_LOOSE mantem o nome de sempre."""
    return stage["name"] if stage["folder"] == "base_sel" else stage["folder"]


def apply_stages(node, channel, stages, paths_config=None, upto=None):
    """Aplica as etapas (so os cortes RUN3 das que tem apply) a `node`, sem relatorio."""
    nodes, applied = {}, {}
    for st in stages:
        flat, path = load_stage_cuts(channel, st, paths_config)
        branches.require(node, required_columns(flat), f"{path} ({channel})")
        node = define_derived(node, flat)
        q = run3_expression(flat, branches.columns(node)) if st["apply"] else ""
        if q:
            node = node.Filter(q, st["name"])
        nodes[st["name"]], applied[st["name"]] = node, q or None
        if upto and st["name"] == upto:
            break
    return nodes, applied


class _LevelCounts:
    """Agenda Count() (MC, dado, sideband de dado) em cada nivel da cadeia."""

    def __init__(self, sideband_expr):
        self.sideband_expr = sideband_expr
        self.order = []
        self.booked = {}

    def book(self, name, mc_node, dt_node):
        self.order.append(name)
        self.booked[name] = {
            "mc": mc_node.Count(), "data": dt_node.Count(),
            "data_sideband": dt_node.Filter(self.sideband_expr).Count(),
        }

    def values(self):
        return {name: {k: int(v.GetValue()) for k, v in res.items()} for name, res in self.booked.items()}

    def table(self, kind, base):
        values = self.values()
        return stage_table([{"name": name, "n": values[name][kind]} for name in self.order], base=base)


def _presentation_settings(channel, mass_branch, paths_config):
    path = datasets.final_mass_config_path(channel, paths_config)
    if not path or not os.path.exists(path):
        return None
    with open(path, "r") as f:
        fm = (yaml.safe_load(f) or {}).get("final_mass")
    if not fm or "mass_range_mev" not in fm:
        return None
    region = fm.get("signal_region_mev", datasets.DEFAULT_SIGNAL_REGION_MEV)
    return {"xlim": [float(x) for x in fm["mass_range_mev"]], "bins": int(fm.get("bins", 120)),
            "signal_region": [float(x) for x in region], "mass_branch": mass_branch}


def _book_mass_level(node, pres):
    xmin, xmax = pres["xlim"]
    smin, smax = pres["signal_region"]
    g = node.Define(MASS_TMP, pres["mass_branch"])
    return {
        "hist": g.Histo1D((f"h_stage_mass_{next(_HIST_IDS)}", "", pres["bins"], xmin, xmax), MASS_TMP),
        "n_total": g.Filter(f"{MASS_TMP} >= {xmin} && {MASS_TMP} <= {xmax}").Count(),
        "n_signal": g.Filter(f"{MASS_TMP} >= {smin} && {MASS_TMP} <= {smax}").Count(),
    }


def _mass_level_values(booked):
    th = booked["hist"].GetValue()
    return {"counts": [int(round(th.GetBinContent(i))) for i in range(1, th.GetNbinsX() + 1)],
            "n_total": int(booked["n_total"].GetValue()), "n_signal": int(booked["n_signal"].GetValue())}


def dalitz_settings(ch, dt_node, mc_node):
    """Config do Dalitz (configs/dalitz/dalitz.yaml), ou None se nao da pra usar (colunas ausentes, expressoes que
    nao compilam)."""
    try:
        from . import dalitz
        dcfg = dalitz.load_config()
        cols = {"data": branches.columns(dt_node), "mc": branches.columns(mc_node)}
        for sample in ("data", "mc"):
            cc, _, _ = dalitz._sample_columns(dcfg, sample, ch)
            missing = [cc[k] for k in ("m12", "m13", "m23", "bmass") if cc[k] not in cols[sample]]
            if missing:
                raise KeyError(f"colunas ausentes no {sample}: {missing}")
        if not dalitz.ensure_rdf_helpers():
            return None
        dalitz.probe_stage_dalitz(ch, dcfg)
        return dcfg
    except Exception as e:
        print(f"[AVISO] Dalitz dos niveis nao gravados desligado: {e}")
        return None


def _book_dalitz(ch, dt_node, mc_node, dcfg):
    from . import dalitz
    return {"data": dalitz.book_stage_dalitz(dt_node, ch, "data", dcfg),
            "mc": dalitz.book_stage_dalitz(mc_node, ch, "mc", dcfg)}


def _dump_stage_dalitz(ch, dcfg, levels, results_root, paths_config):
    from . import dalitz
    layout = dalitz.channel_layout(ch, dcfg)
    fold = layout[1]
    obj = {"channel": ch, "units": "MeV", "m_b_mev": float(dcfg["m_b_mev"]),
           "mass_window_mev": float(dcfg["mass_window_mev"]),
           "sq_pair": [int(i) for i in sorted(dalitz.sq_triplet(layout)[:2])],
           "bins_norm": list(dalitz.dalitz_bins(dcfg, "dalitz", fold, ch)),
           "bins_sq": list(dalitz.dalitz_bins(dcfg, "square", fold, ch)),
           "data_mass_constraint": dalitz.data_dtf(dcfg),
           "levels": {name: {s: dalitz.stage_dalitz_values(b) for s, b in booked.items()}
                      for name, booked in levels.items()}}
    path = datasets.stage_dalitz_path(ch, results_root, paths_config)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(obj, f, default_flow_style=None, sort_keys=False)
    print(f"[INFO] Dalitz dos niveis nao gravados ({', '.join(levels)}) salvo em: {path}")


def input_files(channel, paths_config=None, cli_data_pattern=None, cli_mc_pattern=None):
    """({amostra: [arquivos]} de dado, idem de MC, settings do grupo) -- erro explicito se faltar."""
    settings = datasets.input_settings(channel, paths_config)
    if not settings:
        raise KeyError(f"configs/paths.yaml: canal {channel} sem entrada em input.channels")
    out = []
    for kind, cli in (("data", cli_data_pattern), ("mc", cli_mc_pattern)):
        if cli:
            files = sorted(glob.glob(cli))
            if not files:
                raise FileNotFoundError(f"[{channel}] nenhum arquivo casa {cli}")
            out.append({"": files})
        else:
            out.append(datasets.sample_files(channel, kind, paths_config))
    for key in ("data_tree", "mc_tree"):
        if not settings.get(key):
            raise KeyError(f"configs/paths.yaml: input.groups.{settings['group']}.{key} nao definido")
    return out[0], out[1], settings


_SID_IDS = itertools.count()


def tag_samples(rdf, samples):
    """Coluna sample_id (indice da amostra na ordem do paths.yaml) a partir do arquivo de origem de cada evento
    (DefinePerSample)."""
    import ROOT

    names = list(samples)
    fn = f"btohhh_sample_id_{next(_SID_IDS)}"
    body = "".join(f'  if (id.Contains("{f}")) return {k};\n' for k, n in enumerate(names) for f in samples[n])
    ROOT.gInterpreter.Declare(f"int {fn}(const ROOT::RDF::RSampleInfo &id) {{\n{body}  return -1;\n}}")
    return rdf.DefinePerSample("sample_id", f"{fn}(rdfsampleinfo_)"), names


def book_snapshots_per_sample(node, kind, names, columns, out_path):
    """Agenda um Snapshot LAZY por amostra (Filter sample_id == k) -- nada roda ainda."""
    booked = {}
    for k, name in enumerate(names):
        out = out_path(name)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        opts = snapshot_options(lazy=True)
        part = node.Filter(f"sample_id == {k}", f"sample_{name or 'unica'}")
        booked[name] = (out, part.Snapshot(OUTPUT_TREE, out + ".tmp", columns, opts), part.Count())
    return {"kind": kind, "booked": booked, "lost": node.Filter("sample_id < 0").Count()}


def finish_snapshots(channel, reservations):
    """Dispara o loop (o primeiro GetValue roda TODOS os Snapshots agendados no mesmo grafo) e so entao renomeia os
    .tmp."""
    for r in reservations:
        for _, snap, _ in r["booked"].values():
            snap.GetValue()
    for r in reservations:
        lost = int(r["lost"].GetValue())
        if lost:
            raise RuntimeError(f"{channel} {r['kind']}: {lost} eventos sem amostra (sample_id < 0)")
    try:
        for r in reservations:
            for path, _, cnt in r["booked"].values():
                verify_root(path + ".tmp", OUTPUT_TREE, cnt.GetValue())
    except Exception:
        for r in reservations:
            for path, _, _ in r["booked"].values():
                if os.path.exists(path + ".tmp"):
                    os.remove(path + ".tmp")
        raise
    out = []
    for r in reservations:
        res = {}
        for name, (path, _, cnt) in r["booked"].items():
            os.replace(path + ".tmp", path)
            res[name] = (path, int(cnt.GetValue()))
        out.append(res)
    return out


def snapshot_per_sample(node, channel, level, kind, names, columns, results_root, paths_config):
    """Um Snapshot por amostra do nivel, todos no MESMO loop; grava atomico. {amostra: (arquivo, contagem)}."""
    r = book_snapshots_per_sample(node, kind, names, columns, lambda name: datasets.dataset_sample_path(
        channel, level, kind, name, results_root, paths_config))
    return finish_snapshots(channel, [r])[0]


def run_selection_chain(channel, paths_config=None, cli_data_pattern=None, cli_mc_pattern=None,
                        results_root=".", max_files_data=None):
    """Roda a selecao acumulada do canal e grava o L2. Devolve {"data", "mc", "summary"}."""
    ch = chreg.get(channel)
    sel = datasets.selection_settings(paths_config)
    topts = truth_options(sel["mc_truth"])
    samples_dt, samples_mc, settings = input_files(ch.name, paths_config, cli_data_pattern, cli_mc_pattern)
    if max_files_data:
        samples_dt = {n: f[:int(max_files_data)] for n, f in samples_dt.items()}
    files_data = [f for fs in samples_dt.values() for f in fs]
    files_mc = [f for fs in samples_mc.values() for f in fs]

    enable_implicit_mt(paths_config)
    print(f"\n{'#'*80}\n# SELECAO ACUMULADA [{ch.name}]: {' -> '.join(s['name'] for s in datasets.channel_stages(ch.name, paths_config))}\n"
          f"# dado: {len(samples_dt)} amostra(s), {len(files_data)} arquivo(s) [{settings['data_tree']}] | "
          f"MC: {len(samples_mc)} amostra(s), {len(files_mc)} arquivo(s) [{settings['mc_tree']}]"
          f" | esquema: {settings['schema']}\n{'#'*80}")

    raw_dt, aliases_dt = open_input(files_data, settings["data_tree"], settings["schema"])
    raw_mc, aliases_mc = open_input(files_mc, settings["mc_tree"], settings["schema"])
    frac = datasets.data_fraction_filter(paths_config)
    if frac:
        raw_dt = raw_dt.Filter(frac, "data_fraction")
        print(f"[INFO] Dado: so {datasets.data_fraction(paths_config):.0%} dos eventos ({frac}; input.data.fraction)")
    raw_dt, names_dt = tag_samples(raw_dt, samples_dt)
    raw_mc, names_mc = tag_samples(raw_mc, samples_mc)
    dt0, steps_dt = reconstruct(raw_dt, ch.name, is_mc=False)
    mc0, steps_mc = reconstruct(raw_mc, ch.name, is_mc=True, truth_mode="ordered", truth_opts=topts)
    print(f"[INFO] Truth matching do MC (antes dos cortes):\n{truth_expression(ch.name, 'ordered', **topts)}\n")

    mass_branch = resolve_mass_branch_data(ch.name, None, paths_config or "configs/paths.yaml")
    sideband_mev = resolve_sideband_cut_mev(None, paths_config or "configs/paths.yaml", ch.name)
    sb_expr = sideband_expression(mass_branch, sideband_mev)
    pres = _presentation_settings(ch.name, mass_branch, paths_config)

    counts = _LevelCounts(sb_expr)
    counts.book("input", steps_mc[0][2], steps_dt[0][2])
    counts.book("mc_truth", mc0, dt0)
    base_counts_mc = [n.Count() for (_, _, n) in steps_mc]
    base_counts_dt = [n.Count() for (_, _, n) in steps_dt]
    scale_probe = dt0.Mean(mass_branch)
    dz = dalitz_settings(ch.name, dt0, mc0)
    dz_levels = {}
    stages = datasets.channel_stages(ch.name, paths_config)
    last_stage = stages[-1]["name"]

    analyzers, applied, pres_levels = [], {}, {}
    saved = {st for st, _, lvl in datasets.stage_datasets(ch.name, paths_config) if lvl == OUTPUT_LEVEL}
    stage_snaps = []
    cur_mc, cur_dt = mc0, dt0
    for st in stages:
        flat, path = load_stage_cuts(ch.name, st, paths_config)
        need = required_columns(flat)
        branches.require(cur_mc, need, f"{path} (MC {ch.name})")
        branches.require(cur_dt, need, f"{path} (dado {ch.name})")
        an = EfficiencyAnalyzer(ch.name, flat, suffix=stage_suffix(st), folder_prefix=st["folder"],
                                results_root=results_root, mass_branch_data=mass_branch,
                                sideband_cut=sb_expr, sideband_cut_mev=sideband_mev, make_plots=st["apply"])
        cur_mc, cur_dt = define_derived(cur_mc, flat), define_derived(cur_dt, flat)
        analyzers.append((an, an.book(cur_mc, cur_dt, sideband_query=sb_expr)))
        if st["apply"]:
            q_mc = run3_expression(flat, branches.columns(cur_mc))
            q_dt = run3_expression(flat, branches.columns(cur_dt))
            if q_mc != q_dt:
                raise ValueError(f"[{ch.name}/{st['name']}] corte RUN3 difere entre dado e MC:\n  dado: {q_dt}\n  MC:   {q_mc}")
            if q_dt:
                cur_mc, cur_dt = cur_mc.Filter(q_mc, st["name"]), cur_dt.Filter(q_dt, st["name"])
            applied[st["name"]] = q_dt or None
            print(f"[INFO] Corte aplicado em '{st['name']}':\n{q_dt or '(nenhum corte RUN3)'}\n")
        else:
            applied[st["name"]] = None
            print(f"[INFO] Etapa '{st['name']}': so relatorio (apply: false), nada filtrado.")
        counts.book(st["name"], cur_mc, cur_dt)
        if st["name"] in saved:
            stage_snaps.append((st["name"], *[book_snapshots_per_sample(
                node, kind, names, output_columns(node, aliases, keep=sel["output_columns"]),
                lambda name, _st=st["name"], _k=kind: datasets.stage_sample_path(
                    ch.name, _st, _k, name, results_root, paths_config))
                for node, kind, names, aliases in ((cur_dt, "data", names_dt, aliases_dt),
                                                   (cur_mc, "mc", names_mc, aliases_mc))]))
        level_name = st["folder"] if st["folder"] != "base_sel" else st["name"]
        if pres:
            pres_levels[level_name] = _book_mass_level(cur_dt, pres)
        if dz and st["apply"] and st["name"] != last_stage:
            dz_levels[level_name] = _book_dalitz(ch.name, cur_dt, cur_mc, dz)

    l2_dt = book_snapshots_per_sample(cur_dt, "data", names_dt, output_columns(cur_dt, aliases_dt, keep=sel["output_columns"]),
                                      lambda n: datasets.dataset_sample_path(ch.name, OUTPUT_LEVEL, "data", n, results_root, paths_config))
    l2_mc = book_snapshots_per_sample(cur_mc, "mc", names_mc, output_columns(cur_mc, aliases_mc, keep=sel["output_columns"]),
                                      lambda n: datasets.dataset_sample_path(ch.name, OUTPUT_LEVEL, "mc", n, results_root, paths_config))
    print(f" Salvando por amostra (dado: {names_dt} | MC: {names_mc}): "
          f"{' -> '.join([n for n, _, _ in stage_snaps] + [OUTPUT_LEVEL])}")
    done = finish_snapshots(ch.name, [l2_dt, l2_mc] + [r for _, rd, rm in stage_snaps for r in (rd, rm)])
    written_dt, written_mc = done[0], done[1]
    written_stages = {name: {"data": done[2 + 2 * i], "mc": done[3 + 2 * i]} for i, (name, _, _) in enumerate(stage_snaps)}
    for name, by_kind in written_stages.items():
        for kind, res in by_kind.items():
            for smp, (path, n) in res.items():
                print(f"[OK] {ch.name} {name} ({kind}, {smp or 'unica'}): {n} -> {path}")
    out_dt = datasets.dataset_path(ch.name, OUTPUT_LEVEL, "data", results_root, paths_config)
    out_mc = datasets.dataset_path(ch.name, OUTPUT_LEVEL, "mc", results_root, paths_config)

    sideband_expression(mass_branch, sideband_mev, scale_probe.GetValue())
    for an, booking in analyzers:
        an.finalize(booking)

    options = {"schema": settings["schema"], "data_tree": settings["data_tree"], "mc_tree": settings["mc_tree"],
               "mc_truth": dict(topts, mode="ordered"),
               "aliases_used": {"data": len(aliases_dt), "mc": len(aliases_mc)},
               "samples": {"data": {n or "(unica)": {"input_files": samples_dt[n], "output": written_dt[n][0],
                                                     "n_L2": written_dt[n][1], "sample_id": k}
                                    for k, n in enumerate(names_dt)},
                           "mc": {n or "(unica)": {"input_files": samples_mc[n], "output": written_mc[n][0],
                                                   "n_L2": written_mc[n][1], "sample_id": k}
                                  for k, n in enumerate(names_mc)}},
               "stage_datasets": {st: {kind: {n or "(unica)": {"output": path, "n": cnt} for n, (path, cnt) in res.items()}
                                       for kind, res in by_kind.items()} for st, by_kind in written_stages.items()}}
    summary_path = _write_reports(ch.name, counts, steps_dt, steps_mc, base_counts_dt, base_counts_mc, sb_expr,
                                  mass_branch, applied, options, out_dt, out_mc, results_root, paths_config,
                                  base_stages=[st["name"] for st in stages if st["folder"] == "base_sel"])
    if pres:
        _dump_yaml(datasets.stage_mass_path(ch.name, results_root, paths_config), {
            "channel": ch.name, "mass_branch": mass_branch, "units": "MeV", "xlim": pres["xlim"],
            "bins": pres["bins"], "signal_region_mev": pres["signal_region"],
            "levels": {name: _mass_level_values(b) for name, b in pres_levels.items()},
        })
    if dz_levels:
        _dump_stage_dalitz(ch.name, dz, dz_levels, results_root, paths_config)
    return {"data": out_dt, "mc": out_mc, "summary": summary_path}


def run_stage_dalitz_only(channel, paths_config=None, results_root="."):
    """So o Dalitz dos niveis NAO gravados (stage_dalitz_<CH>.yaml, usado pelo final mass) com os bins do dalitz.yaml de
    agora: a mesma cadeia de cortes da run_selection_chain, um loop so, sem gravar L2, niveis nem relatorios."""
    ch = chreg.get(channel)
    sel = datasets.selection_settings(paths_config)
    topts = truth_options(sel["mc_truth"])
    samples_dt, samples_mc, settings = input_files(ch.name, paths_config)
    enable_implicit_mt(paths_config)
    raw_dt, _ = open_input([f for fs in samples_dt.values() for f in fs], settings["data_tree"], settings["schema"])
    frac = datasets.data_fraction_filter(paths_config)
    if frac:
        raw_dt = raw_dt.Filter(frac, "data_fraction")
    raw_mc, _ = open_input([f for fs in samples_mc.values() for f in fs], settings["mc_tree"], settings["schema"])
    raw_dt, _ = tag_samples(raw_dt, samples_dt)
    raw_mc, _ = tag_samples(raw_mc, samples_mc)
    dt0, _ = reconstruct(raw_dt, ch.name, is_mc=False)
    mc0, _ = reconstruct(raw_mc, ch.name, is_mc=True, truth_mode="ordered", truth_opts=topts)
    dz = dalitz_settings(ch.name, dt0, mc0)
    if not dz:
        raise RuntimeError(f"[{ch.name}] Dalitz dos niveis nao gravados indisponivel (ver o aviso acima)")
    stages = datasets.channel_stages(ch.name, paths_config)
    last_stage = stages[-1]["name"]
    dz_levels = {}
    cur_mc, cur_dt = mc0, dt0
    for st in stages:
        flat, path = load_stage_cuts(ch.name, st, paths_config)
        need = required_columns(flat)
        branches.require(cur_mc, need, f"{path} (MC {ch.name})")
        branches.require(cur_dt, need, f"{path} (dado {ch.name})")
        cur_mc, cur_dt = define_derived(cur_mc, flat), define_derived(cur_dt, flat)
        if st["apply"]:
            q_mc = run3_expression(flat, branches.columns(cur_mc))
            q_dt = run3_expression(flat, branches.columns(cur_dt))
            if q_mc != q_dt:
                raise ValueError(f"[{ch.name}/{st['name']}] corte RUN3 difere entre dado e MC:\n  dado: {q_dt}\n  MC:   {q_mc}")
            if q_dt:
                cur_mc, cur_dt = cur_mc.Filter(q_mc, st["name"]), cur_dt.Filter(q_dt, st["name"])
        level_name = st["folder"] if st["folder"] != "base_sel" else st["name"]
        if st["apply"] and st["name"] != last_stage:
            dz_levels[level_name] = _book_dalitz(ch.name, cur_dt, cur_mc, dz)
    print(f"[INFO] {ch.name}: Dalitz dos niveis {', '.join(dz_levels)} (um loop no dado e um no MC)")
    _dump_stage_dalitz(ch.name, dz, dz_levels, results_root, paths_config)
    return datasets.stage_dalitz_path(ch.name, results_root, paths_config)


def _write_reports(ch, counts, steps_dt, steps_mc, base_counts_dt, base_counts_mc, sb_expr, mass_branch,
                   applied, options, out_dt, out_mc, results_root, paths_config, base_stages=("HLT1", "HLT2", "loose_sel")):
    values = counts.values()

    stats = {}
    for kind, steps, booked in (("data", steps_dt, base_counts_dt), ("mc", steps_mc, base_counts_mc)):
        stats[kind] = {"n_raw": values["input"][kind], "n_final": values[REFERENCE][kind],
                       "cuts": cut_records(steps, [int(c.GetValue()) for c in booked])}
    _dump_yaml(os.path.join(results_dir(ch, results_root, "base_sel"), f"base_sel_summary_{ch}.yaml"), {
        "data": stats["data"], "mc": stats["mc"], "mc_truth": options["mc_truth"],
        "applied_cuts": {k: v for k, v in applied.items() if k in base_stages}})

    summary = {
        "channel": ch, "units": {"mass": "MeV/c^2"},
        "stages": counts.order[1:], "cumulative_reference": REFERENCE,
        "mass_branch_data": mass_branch, "sideband_selection": sb_expr,
        "options": options, "applied_cuts": applied, "level_counts": values,
        "mc": counts.table("mc", REFERENCE), "data": counts.table("data", REFERENCE),
        "data_sideband": counts.table("data_sideband", REFERENCE),
        "persisted": {"level": OUTPUT_LEVEL, "data": out_dt, "mc": out_mc},
    }
    path = _dump_yaml(datasets.selection_summary_path(ch, results_root, paths_config), summary)

    print(f"\n{'='*20} EFICIENCIA POR ETAPA [{ch}] (acumulada = N_after / N_{REFERENCE}) {'='*20}")
    for kind in ("mc", "data", "data_sideband"):
        print("\n".join(format_table(summary[kind], f"  [{kind}]")))
    print(f"[INFO] Resumo da selecao acumulada salvo em: {path}")
    return path
