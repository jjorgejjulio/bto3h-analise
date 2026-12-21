"""PREFLIGHT -- rode na maquina dos dados ANTES do pipeline."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import glob
import os
import re
from collections import Counter

import numpy as np
import yaml

from utils_selections import channels as chreg
from utils_selections import branches, datasets, masses, preflight, truth

_PART_RE = re.compile(r"_part\d+(?=\.root$)")


def _trees(path):
    import uproot
    out = {}
    with uproot.open(path) as f:
        for key, cls in f.classnames().items():
            if cls in ("TTree", "ROOT::RNTuple"):
                name = key.split(";")[0]
                try:
                    out[name] = int(f[key].num_entries)
                except Exception:
                    out[name] = None
    return out


def _arrays(path, tree, names, n, schema):
    """Arrays pelos nomes CANONICOS (resolvendo os aliases do esquema, se houver)."""
    import uproot
    with uproot.open(path) as f:
        t = f[tree]
        keys = set(t.keys())
        aliases = branches.canonical_aliases(keys, schema)
        src = {b: (b if b in keys else aliases.get(b)) for b in names}
        src = {b: s for b, s in src.items() if s}
        raw = t.arrays(list(dict.fromkeys(src.values())), library="np", entry_stop=n)
        return {b: raw[s] for b, s in src.items()}, keys, aliases


def _mass(a, prefix, species):
    e, p = 0.0, np.zeros((3, len(a[f"p1_{prefix}PX"])))
    for i, s in enumerate(species, start=1):
        v = np.vstack([a[f"p{i}_{prefix}{c}"] for c in ("PX", "PY", "PZ")]).astype(float)
        e = e + np.sqrt((v ** 2).sum(0) + chreg.MASS_MEV[s] ** 2)
        p += v
    return np.sqrt(np.clip(e ** 2 - (p ** 2).sum(0), 0, None))


def inspect_channel(ch_name, n_entries, paths_config):
    ch = chreg.get(ch_name)
    s = datasets.input_settings(ch.name, paths_config)
    rep = {"group": s["group"], "schema": s["schema"], "problems": []}
    for kind, tree in (("data", s["data_tree"]), ("mc", s["mc_tree"])):
        patterns = datasets.input_samples(ch.name, kind, paths_config)
        per_sample, files, owner = {}, [], {}
        for name, pattern in patterns.items():
            fs = sorted(glob.glob(pattern or ""))
            per_sample[name or "(unica)"] = {"pattern": pattern, "n_files": len(fs),
                                             "GB": round(sum(os.path.getsize(f) for f in fs) / 1e9, 3)}
            if not fs:
                rep["problems"].append(f"{kind}: amostra {name or '(unica)'!r} nao casa nenhum arquivo ({pattern})")
            for f in fs:
                if f in owner:
                    rep["problems"].append(f"{kind}: {f} casa as amostras {owner[f]!r} e {name!r} (padroes sobrepostos)")
                owner[f] = name
            files += fs
        pattern = list(patterns.values())
        r = {"samples": per_sample, "tree": tree, "files": [{"path": f, "GB": round(os.path.getsize(f) / 1e9, 3)} for f in files]}
        stems = Counter(_PART_RE.sub("", os.path.basename(f)) for f in files)
        dup = [st for st, c in stems.items() if c > 1 and any(os.path.basename(f) == st for f in files)]
        if dup:
            rep["problems"].append(f"{kind}: arquivo juntado E partes casam o mesmo glob ({dup}) -- contagem duplicada")
        if not files:
            rep["problems"].append(f"{kind}: nenhum arquivo casa {pattern}")
            rep[kind] = r
            continue
        trees = _trees(files[0])
        r["trees_first_file"] = trees
        if tree not in trees:
            rep["problems"].append(f"{kind}: arvore {tree} ausente em {files[0]} (tem: {sorted(trees)})")
            rep[kind] = r
            continue
        need = preflight.required_branches(ch.name, kind, paths_config)
        extra = ["B_M", "B_DTF_PV_MB_M"]
        a, keys, aliases = _arrays(files[0], tree, list(dict.fromkeys(need + extra)), n_entries, s["schema"])
        res = preflight.check_columns(ch.name, kind, keys | set(aliases), paths_config)
        r["missing_branches"] = res["missing"]
        if res["missing"]:
            rep["problems"].append(f"{kind}: branches exigidos ausentes: {res['missing']}")
        if aliases:
            r["note"] = f"esquema {s['schema']}: {len(aliases)} aliases canonicos -> nomes do arquivo"
        if all(f"p{i}_{c}" in a for i in (1, 2, 3) for c in ("PX", "PY", "PZ")):
            ptot = np.sqrt(sum(a[f"p1_{c}"].astype(float) ** 2 for c in ("PX", "PY", "PZ")))
            r["median_p1_P_MeV"] = float(np.median(ptot))
            hyp = chreg.TREE_GROUP_HYPOTHESIS[ch.tree_group]
            m_tree = _mass(a, "", hyp)
            r["median_mass_tree_hypothesis_MeV"] = float(np.median(m_tree))
            r["median_mass_channel_hypothesis_MeV"] = float(np.median(_mass(a, "", ch.species)))
            if "B_M" in a:
                r["median_abs(m_recomputed - B_M)_MeV"] = float(np.median(np.abs(m_tree - a["B_M"])))
            native = masses.channel_mass(ch.name)          # massa NATIVA do canal (o pipeline nao recalcula): so confere
            if native in a:
                r["native_channel_mass"] = native
                r["median_native_mass_MeV"] = float(np.median(a[native]))
                r[f"median_abs(m_recomputed_channel_hyp - {native})_MeV"] = float(
                    np.median(np.abs(_mass(a, "", ch.species) - np.asarray(a[native], dtype=float))))
            if not (1e3 < r["median_p1_P_MeV"] < 1e6):
                rep["problems"].append(f"{kind}: |p1| mediano = {r['median_p1_P_MeV']:.4g} -- nao parece MeV/c")
        if kind == "mc" and all(b in a for b in truth.truth_branches()):
            comp = Counter(tuple(int(abs(x)) for x in row) for row in zip(*(a[f"p{i}_TRUEID"] for i in (1, 2, 3))))
            r["truth_composition_top"] = [[list(k), v] for k, v in comp.most_common(5)]
            for mode in ("ordered", "physical"):
                r[f"truth_{mode}_fraction"] = float(np.mean(truth.truth_mask(a, ch.name, mode)))
            if r["truth_physical_fraction"] < 0.5:
                rep["problems"].append(f"mc: so {r['truth_physical_fraction']:.1%} passa o truth matching de {ch.name} "
                                       f"(arquivo de MC errado para o canal?)")
            if all(f"p{i}_DTF_PV_MB_{c}" in a for i in (1, 2, 3) for c in ("PX", "PY", "PZ")):
                ok = truth.truth_mask(a, ch.name, "physical")
                m_dtf = _mass(a, "DTF_PV_MB_", chreg.TREE_GROUP_HYPOTHESIS[ch.tree_group])[ok]
                m_dtf_ch = _mass(a, "DTF_PV_MB_", ch.species)[ok]
                r["dtf_constraint_tree_hyp_frac_1MeV"] = float(np.mean(np.abs(m_dtf - chreg.B_MASS_MEV) < 1.0))
                r["dtf_m123_channel_hyp_median_MeV"] = float(np.median(m_dtf_ch)) if m_dtf_ch.size else None
        rep[kind] = r
    return rep


def main():
    p = argparse.ArgumentParser(description="Preflight das entradas do pipeline")
    p.add_argument("--paths-config", default=None)
    p.add_argument("--channels", nargs="*", default=list(chreg.CHANNEL_ORDER))
    p.add_argument("--entries", type=int, default=50000, help="entradas lidas por arquivo (estatisticas)")
    a = p.parse_args()
    report = {}
    for ch in chreg.ordered(a.channels):
        print(f"\n===== {ch}")
        try:
            report[ch] = inspect_channel(ch, a.entries, a.paths_config)
        except Exception as e:
            report[ch] = {"problems": [f"erro: {type(e).__name__}: {e}"]}
        for prob in report[ch]["problems"]:
            print(f"  [PROBLEMA] {prob}")
        for kind in ("data", "mc"):
            r = report[ch].get(kind) or {}
            keys = [k for k in r if k.startswith(("median", "truth", "dtf"))]
            print(f"  {kind}: {len(r.get('files', []))} arquivo(s) | " + ", ".join(f"{k}={r[k]}" for k in keys))
    out = os.path.join(datasets.results_root(a.paths_config), "RESULTS_PREFLIGHT", "inspect_inputs.yaml")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        yaml.dump(report, f, default_flow_style=False, sort_keys=False)
    n_bad = sum(1 for r in report.values() if r["problems"])
    print(f"\nRelatorio: {out}\n{n_bad} canal(is) com problema(s)")
    return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
