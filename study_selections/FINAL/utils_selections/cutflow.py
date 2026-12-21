"""UMA regra so pra tabela de eficiencia por etapa (usada pela selecao acumulada, pelo resumo final e pela tabela do
final_mass), pra todos os canais."""


def stage_table(stages, base=None):
    """stages: [{"name", "label" (opcional), "n" (int ou None = sem dado)}] na ordem da selecao."""
    rows, prev, n_base = [], None, None
    for s in stages:
        n = s.get("n")
        row = {"stage": s["name"], "label": s.get("label", s["name"]), "n_before": None, "n_after": None,
               "stage_efficiency": None, "cumulative_efficiency": None}
        if n is not None:
            n = int(n)
            row["n_after"] = n
            if prev is not None:
                row["n_before"] = prev
                row["stage_efficiency"] = float(n / prev) if prev > 0 else 0.0
            if n_base is None and (base is None or s["name"] == base):
                n_base = n
            if n_base is not None:
                row["cumulative_efficiency"] = float(n / n_base) if n_base > 0 else 0.0
            prev = n
        rows.append(row)
    return rows


def format_table(rows, title):
    """Linhas de texto da tabela (console/log)."""
    def cell(v, fmt):
        return "-" if v is None else format(v, fmt)

    lines = [title, f"  {'Stage':<20} {'N before':>12} {'N after':>12} {'Stage eff.':>11} {'Cum. eff.':>10}"]
    for r in rows:
        lines.append(f"  {r['label']:<20} {cell(r['n_before'], ',d'):>12} {cell(r['n_after'], ',d'):>12} "
                     f"{cell(r['stage_efficiency'], '.4f'):>11} {cell(r['cumulative_efficiency'], '.4f'):>10}")
    return lines
