"""Cross-feed ORIGEM -> DESTINO (configs/crossfeed/crossfeed.yaml)."""

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse

from utils_selections import channels as chreg
from utils_selections import crossfeed, datasets
from utils_selections.persist import enable_implicit_mt


def main():
    p = argparse.ArgumentParser(description="Amostras de cross-feed, fits das massas refletidas e tabela de eficiencia")
    p.add_argument("action", choices=["produce", "fit", "table", "all"])
    p.add_argument("--src", choices=list(chreg.CHANNEL_ORDER))
    p.add_argument("--dst", nargs="+", choices=list(chreg.CHANNEL_ORDER),
                   help="destino(s); produce/table: so esses (default: todos os da config)")
    p.add_argument("--kind", choices=list(datasets.CROSSFEED_KINDS), default="study")
    p.add_argument("--paths-config", default=None)
    p.add_argument("--config", default=None, help="default: configs/crossfeed/crossfeed.yaml")
    a = p.parse_args()

    cfg = crossfeed.load_config(a.config)
    datasets.channel_order(a.paths_config)
    if a.action == "table":
        crossfeed.efficiency_table(a.kind, cfg, a.paths_config, dsts=a.dst)
        return
    enable_implicit_mt(a.paths_config)
    if a.action == "produce":
        if not a.src:
            p.error("produce precisa de --src")
        crossfeed.produce(a.src, a.kind, cfg, a.paths_config, dsts=a.dst)
    elif a.action == "fit":
        if not (a.src and a.dst and len(a.dst) == 1):
            p.error("fit precisa de --src e de UM --dst")
        crossfeed.fit(a.src, a.dst[0], a.kind, cfg, a.paths_config)
    else:
        srcs = chreg.ordered({s for s, _ in crossfeed.pairs(cfg)})
        for s in srcs:
            if a.src and s != a.src:
                continue
            crossfeed.produce(s, a.kind, cfg, a.paths_config, dsts=a.dst)
        for s, d in crossfeed.pairs(cfg):
            if (not a.src or s == a.src) and (not a.dst or d in a.dst):
                crossfeed.fit(s, d, a.kind, cfg, a.paths_config)
        crossfeed.efficiency_table(a.kind, cfg, a.paths_config, dsts=a.dst)


if __name__ == "__main__":
    main()
