"""Dalitz plot do dado e do MC do fit final, SEPARADO POR CARGA (B- a esquerda, B+ a direita), um PDF por amostra,
na subpasta dalitz/ do fit final (RESULTS_FINAL_FIT/<CH>/dalitz/)."""

import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _charge_column(cfg):
    """Nome da branch de carga (charge_branch do final_fit.yaml)."""
    col = str(cfg.get("charge_branch", "B_CHARGE")).strip()
    if not re.fullmatch(r"[A-Za-z_]\w*", col):
        raise ValueError(f"charge_branch={col!r} nao e o nome de uma branch")
    return col


def _panel_off(ax, text):
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=40)


def plot_dalitz_by_charge(cfg, out_dir, dalitz_config=None):
    """Grava DALITZ_DATA_<CH>.pdf e DALITZ_MC_<CH>.pdf em out_dir."""
    from utils_selections import dalitz as dz

    ch = cfg["channel"]
    dcfg = dz.load_config(dalitz_config or dz.DEFAULT_CONFIG)
    layout = dz.channel_layout(ch, dcfg)
    bins_sq, bins_norm = dz.dalitz_bins(dcfg, "square", layout[1], ch), dz.dalitz_bins(dcfg, "dalitz", layout[1], ch)
    charge_col = _charge_column(cfg)
    samples = (("data", "Data", cfg["data"], cfg["tree"]), ("mc", "MC", cfg["mc"], cfg["tree"]))
    charges = (("minus", r"$B^{-}$", lambda c: c < 0), ("plus", r"$B^{+}$", lambda c: c > 0))

    os.makedirs(out_dir, exist_ok=True)
    outputs = []
    for sample, tag, path, tree in samples:
        print(f"[DALITZ {ch}] {tag}: {path}")
        df = dz.read_sample(path, ch, sample, {**dcfg, "tree_name": tree}, extra_cols=(charge_col,))
        if df is None or df.empty:
            print(f"[AVISO] Dalitz {tag} ({ch}) pulado: sem eventos (arquivo, colunas ou janela de massa).")
            continue
        if charge_col not in df.columns:
            print(f"[AVISO] Dalitz {tag} ({ch}) pulado: o arquivo nao tem a coluna de carga '{charge_col}'.")
            continue
        pt = dz.plot_type_for(sample)
        with dz.reference_style():
            fig, axes = plt.subplots(1, 2, figsize=(32, 14), squeeze=False)
            for ax, (charge, name, pick) in zip(axes[0], charges):
                sub = df[pick(df[charge_col])]
                print(f"  {tag} {charge}: {len(sub)} eventos")
                if sub.empty:
                    _panel_off(ax, f"{tag} - {name}\n(no data)")
                    continue
                dz.plot_2d_distributions(ax if pt == "square" else None, ax if pt == "dalitz" else None,
                                         sub, f"{tag} - {name}", bins_sq, bins_norm, sample, pt, layout, ch, dcfg)
            fig.tight_layout()
            out_path = os.path.join(out_dir, f"DALITZ_{sample.upper()}_{ch}.pdf")
            fig.savefig(out_path)
            plt.close(fig)
        print(f"  -> {out_path}")
        outputs.append(out_path)
    return outputs
