"""Helpers de layout usados pelos plots do MVA (evaluation e threshold)."""

import numpy as np

_LEGEND_LOCS = ("upper right", "upper left", "lower right", "lower left", "upper center",
                "lower center", "center right", "center left", "center")


def place_legend(fig, ax, handles, labels, curves, areas=(), **kw):
    """Poe a legenda (em ax) onde ela cobre MENOS pontos das curvas."""
    to_frac = ax.transAxes.inverted()

    def sample(axis, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        t = np.linspace(0, len(x) - 1, 1000)
        xy = np.column_stack([np.interp(t, np.arange(len(x)), x), np.interp(t, np.arange(len(y)), y)])
        with np.errstate(divide="ignore", invalid="ignore"):
            return to_frac.transform(axis.transData.transform(xy))

    pts = [sample(*c) for c in curves]
    for c in areas:
        top = sample(*c)
        pts += [np.column_stack([top[:, 0], top[:, 1] * k]) for k in np.linspace(0.0, 1.0, 8)[:-1]]
    pts = np.vstack(pts)
    pts = pts[np.isfinite(pts).all(axis=1)]

    leg = ax.legend(handles, labels, **kw)
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(to_frac)
    w, h, pad = bb.width, bb.height, 0.02
    xs = {"left": pad, "center": 0.5 - w / 2, "right": 1 - pad - w}
    ys = {"lower": pad, "center": 0.5 - h / 2, "upper": 1 - pad - h}
    classic = [(xs[hz or "center"], ys[v]) for v, _, hz in (loc.partition(" ") for loc in _LEGEND_LOCS)]
    grid = [(x, y) for y in np.linspace(pad, 1 - pad - h, 25) for x in np.linspace(pad, 1 - pad - w, 25)]
    cand = np.array(classic + grid)

    x0, x1 = cand[:, :1] - 0.01, cand[:, :1] + w + 0.01
    y0, y1 = cand[:, 1:] - 0.015, cand[:, 1:] + h + 0.015
    px, py = pts[None, :, 0], pts[None, :, 1]
    n = ((px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)).sum(axis=1)
    free = np.flatnonzero(n[:len(classic)] == 0)
    if free.size:
        i = free[0]
    else:
        dist = np.hypot(np.maximum(np.maximum(x0 - px, px - x1), 0), np.maximum(np.maximum(y0 - py, py - y1), 0))
        i = np.lexsort((-dist.min(axis=1), n))[0]
    return ax.legend(handles, labels, loc="lower left", bbox_to_anchor=tuple(cand[i]),
                     bbox_transform=ax.transAxes, borderaxespad=0, **kw)


def fold_offset_into_label(fig, *axes):
    """Tira o "x10^n" que o matplotlib desenha na ponta do eixo (no estilo LHCb2 ele cai em cima do rotulo, que fica
    alinhado na ponta) e poe no proprio rotulo."""
    fig.canvas.draw()
    for ax in axes:
        for axis, get, set_ in ((ax.xaxis, ax.get_xlabel, ax.set_xlabel), (ax.yaxis, ax.get_ylabel, ax.set_ylabel)):
            fmt = axis.get_major_formatter()
            off = fmt.get_offset() if hasattr(fmt, "get_offset") else ""
            if off:
                axis.offsetText.set_visible(False)
                set_(f"{get()} [{off}]")
