"""Registros de corte (n_before/n_after/eficiencia marginal e acumulada) no formato do base_sel_summary_<CH>.yaml, e
um wrapper de compatibilidade para quem ainda chama build_base_selection."""

DEFAULT_HLT1_CUT = None


def build_base_selection(input_files, tree_path, channel, is_mc, schema="run3", channel_cfg=None,
                         truth_mode="ordered", truth_opts=None):
    """(no, passos) da reconstrucao do canal sobre os arquivos -- ver reconstruction.reconstruct."""
    from .reconstruction import open_input, reconstruct

    rdf, _ = open_input(input_files, tree_path, schema)
    return reconstruct(rdf, channel, channel_cfg, is_mc=is_mc, truth_mode=truth_mode, truth_opts=truth_opts)


def cut_record(label, cut, n_before, n_after, n_raw):
    return {
        "label": label, "cut": cut, "n_before": int(n_before), "n_after": int(n_after),
        "eff_marginal": float(n_after / n_before) if n_before > 0 else 0.0,
        "eff_cumulative": float(n_after / n_raw) if n_raw > 0 else 0.0,
    }


def cut_records(steps, counts):
    """Registros por corte (mesmo formato do base_sel_summary_<CH>.yaml de sempre) a partir de `steps`
    (reconstruction.reconstruct) e das contagens (uma por passo, na mesma ordem)."""
    n_raw = counts[0]
    records, n_prev = [], n_raw
    for (label, cut, _), n_after in zip(steps[1:], counts[1:]):
        records.append(cut_record(label, cut, n_prev, n_after, n_raw))
        n_prev = n_after
    return records
