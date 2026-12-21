"""Blocos de run: cada amostra de MC com o periodo dela no dado.

Para cada polaridade, as amostras de MC dela (na ordem do paths.yaml, que e cronologica) dividem os runs do dado da
mesma polaridade nos maiores buracos de RUNNUMBER. O sPlot grava os blocos no splot_summary_<CH>.yaml, e o MVA e o fit
final leem os mesmos blocos de la.
"""

import os

import numpy as np
import yaml

from . import datasets


def polarity(name):
    n = str(name).lower()
    return "MagDown" if "magdown" in n else "MagUp" if "magup" in n else None


def automatic(runs_by_polarity, mc_samples):
    """{amostra de MC: (run inicial, run final)}."""
    out = {}
    for pol, runs in runs_by_polarity.items():
        mine = [s for s in mc_samples if polarity(s) == pol]
        r = np.unique(np.asarray(runs))
        if not mine or not len(r):
            continue
        gaps = np.argsort(np.diff(r))[::-1][:len(mine) - 1]
        edges = [0] + sorted(int(g) + 1 for g in gaps) + [len(r)]
        for s, a, b in zip(mine, edges[:-1], edges[1:]):
            out[s] = (int(r[a]), int(r[b - 1]))
    return out


def resolve(override, runs_by_polarity, mc_samples):
    """Os blocos do config (override, {amostra: [r0, r1]}) ou os automaticos."""
    if override:
        return {s: (int(v[0]), int(v[1])) for s, v in override.items()}
    return automatic(runs_by_polarity, mc_samples)


def assign(runs, pols, blocks):
    """Nome do bloco de cada candidato do dado ("" = fora dos blocos)."""
    runs, pols = np.asarray(runs), np.asarray(pols, dtype=object)
    out = np.full(len(runs), "", dtype=object)
    for b, (r0, r1) in blocks.items():
        out[(runs >= r0) & (runs <= r1) & (pols == polarity(b))] = b
    return out


def label(block, blocks):
    if block not in blocks or polarity(block) is None:
        return "all runs"
    r0, r1 = blocks[block]
    weeks = block.split("_", 1)[1].replace("_", "-") if "_" in block else block
    return f"{polarity(block)} {weeks} (runs {r0}-{r1})"


def summary_path(channel, paths_config=None):
    root = datasets.results_root(paths_config)
    if not os.path.isabs(root):
        root = os.path.normpath(os.path.join(datasets.FINAL_DIR, root))
    return os.path.join(root, f"RESULTS_{channel}", "SPLOT", f"splot_summary_{channel}.yaml")


def from_splot(channel, paths_config=None):
    """Os blocos gravados pelo sPlot do canal (None se o resumo nao existir ou nao tiver blocos)."""
    path = summary_path(channel, paths_config)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        blocks = (yaml.safe_load(f) or {}).get("run_blocks")
    return {s: (int(v[0]), int(v[1])) for s, v in blocks.items()} if blocks else None
