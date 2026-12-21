"""Classe generica que, a partir de um bloco de cortes candidatos vindo de um YAML (formato "cuts"."""

import itertools
import os
import re

import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .common import results_dir
from .cut_expressions import applied_expression, define_derived, flatten_cuts, labelled_cuts, cut_to_cpp
from .plotting import COLORS, FIT_FONTSIZE, FS, apply_lhcb_style, apply_padded_xlim, header

GRID_FONTSIZE = {
    "title": FIT_FONTSIZE["title"] + 8, "label": FIT_FONTSIZE["label"] + 8,
    "tick": FIT_FONTSIZE["tick"] + 8, "legend": FIT_FONTSIZE["legend"] + 4,
}
GRID_FIGSIZE = (54, 32)
HIST_BINS = 100

_HIST_IDS = itertools.count()


def sideband_expression(mass_col, sideband_cut_mev, mass_median=None, sideband_max_mev=None):
    """Sideband de dados das EFICIENCIAS: massa > corte."""
    if mass_median is not None and not (1000.0 < float(mass_median) < 20000.0):
        raise ValueError(f"sideband: mediana de '{mass_col}' = {mass_median:.4g} -- nao parece massa de B em MeV/c^2")
    if sideband_max_mev == "paths":
        from . import datasets
        sideband_max_mev = datasets.mass_windows()["sideband"][1]
    expr = f"{mass_col} > {float(sideband_cut_mev)}"
    return expr if sideband_max_mev is None else f"({expr}) && ({mass_col} < {float(sideband_max_mev)})"


def build_sideband_query(rdf, mass_col, sideband_cut_mev):
    """Como sideband_expression, conferindo a escala da massa em `rdf` (Mean numa coluna so)."""
    return sideband_expression(mass_col, sideband_cut_mev, float(rdf.Mean(mass_col).GetValue()))


class EfficiencyAnalyzer:
    def __init__(self, channel, cuts_config, suffix=None, folder_prefix=None,
                 results_root=None, mc_trueid_filter=None,
                 mass_branch_data="B_HLT2_M", sideband_cut=None,
                 sideband_cut_mev=5500, make_plots=True, filename_override=None):
        """Parameters channel : str cuts_config : dict (bloco do YAML ja carregado) suffix."""
        self.ch = channel
        self.suffix = suffix if suffix else "general"
        sub_folder = folder_prefix if folder_prefix else self.suffix
        self.out_dir = results_dir(channel, results_root or ".", sub_folder)
        self.base_name = f"eff_{self.ch}_{self.suffix}"
        self.filename = filename_override or f"{self.base_name}.yaml"
        self.mc_trueid_filter = mc_trueid_filter
        self.mass_branch_data = mass_branch_data
        self.sideband_cut = sideband_cut
        self.sideband_cut_mev = sideband_cut_mev
        self.make_plots = make_plots

        self.flattened_cuts = flatten_cuts(cuts_config)
        self.hists = {}

        if not self.flattened_cuts:
            print(f"[ERRO CRITICO] Nenhuma configuracao de corte com a chave 'cuts' foi encontrada para o canal {self.ch}!")

    @classmethod
    def from_yaml(cls, yaml_path, channel, suffix=None, folder_prefix=None, results_root=None,
                  mc_trueid_filter=None, mass_branch_data="B_HLT2_M", sideband_cut_mev=5500,
                  make_plots=True, filename_override=None):
        """Analisador do bloco de `channel` (ou do YAML inteiro) em yaml_path."""
        print(f"--- Carregando arquivo de configuracao: {yaml_path} ---")
        with open(yaml_path, "r") as f:
            full_config = yaml.safe_load(f)
        cuts_config = full_config.get(channel, full_config)
        fprefix = cuts_config.get("folder_prefix", folder_prefix) if isinstance(cuts_config, dict) else folder_prefix
        return cls(
            channel=channel, cuts_config=cuts_config, suffix=suffix, folder_prefix=fprefix,
            results_root=results_root, mc_trueid_filter=mc_trueid_filter,
            mass_branch_data=mass_branch_data, sideband_cut_mev=sideband_cut_mev,
            make_plots=make_plots, filename_override=filename_override,
        )

    @classmethod
    def run_from_yaml(cls, yaml_path, rdf_mc_dict, rdf_dt_dict, suffix=None,
                       folder_prefix=None, results_root=None,
                       mc_trueid_filter_fn=None, mass_branch_data="B_HLT2_M",
                       sideband_cut_mev=5500,
                       make_plots=True, filename_override=None):
        """Book + finalize de cada canal (uso avulso, com RDataFrames ja prontos)."""
        analyzers = {}
        for channel, rdf_mc in rdf_mc_dict.items():
            if channel not in rdf_dt_dict:
                print(f"[Aviso] Canal '{channel}' encontrado no MC mas nao nos Dados Reais. Pulando...")
                continue

            print(f"\n>>> Processando Canal: {channel} <<<")
            analyzer = cls.from_yaml(
                yaml_path, channel, suffix=suffix, folder_prefix=folder_prefix, results_root=results_root,
                mc_trueid_filter=mc_trueid_filter_fn(channel) if mc_trueid_filter_fn else None,
                mass_branch_data=mass_branch_data, sideband_cut_mev=sideband_cut_mev,
                make_plots=make_plots, filename_override=filename_override,
            )
            if not analyzer.flattened_cuts:
                continue

            analyzer.finalize(analyzer.book(rdf_mc, rdf_dt_dict[channel]))
            analyzers[channel] = analyzer

        print("\n>>> PROCESSAMENTO CONCLUIDO! <<<")
        return analyzers

    def book(self, rdf_mc, rdf_dt, sideband_query=None):
        """Agenda todas as contagens/histogramas nos nos rdf_mc (MC inteiro) e rdf_dt (dado inteiro."""
        rdf_mc, rdf_dt = define_derived(rdf_mc, self.flattened_cuts), define_derived(rdf_dt, self.flattened_cuts)
        cols_mc = {str(c) for c in rdf_mc.GetColumnNames()}
        cols_dt = {str(c) for c in rdf_dt.GetColumnNames()}

        if self.mc_trueid_filter:
            rdf_mc = rdf_mc.Filter(self.mc_trueid_filter)

        mass_col = self.mass_branch_data
        if mass_col not in cols_dt:
            print(f"[ERRO] Coluna de massa '{mass_col}' nao encontrada nos dados.")
            return None

        sb_expr = self.sideband_cut or sideband_query or build_sideband_query(rdf_dt, mass_col, self.sideband_cut_mev)
        rdf_sb = rdf_dt.Filter(sb_expr)

        booking = {"n_total_mc": rdf_mc.Count(), "n_total_dt": rdf_dt.Count(), "n_total_sb": rdf_sb.Count(),
                   "vars": []}
        acc_mc, acc_sb, acc_dt = {}, {}, {}

        for var, config in self.flattened_cuts.items():
            if var not in cols_mc or var not in cols_dt:
                if not config.get("optional", False):
                    where = "MC" if var not in cols_mc else "dado"
                    raise KeyError(f"[{self.ch}/{self.suffix}] variavel '{var}' do YAML de cortes nao existe no "
                                   f"{where} (marque 'optional: true' se for so um plot opcional)")
                print(f"[INFO] [{self.ch}/{self.suffix}] variavel opcional '{var}' ausente -- fora do relatorio.")
                continue

            x_range = config.get("range", None)
            log_y = config.get("log_y", False)
            xlabel = config.get("xlabel")
            title = config.get("title")

            try:
                declared = list(labelled_cuts(config))
            except ValueError as e:
                raise ValueError(f"{var} (YAML de cortes, suffix={self.suffix}): {e}") from None
            items = []
            for label, cut_expr in declared:
                q_mc = cut_to_cpp(var, cut_expr, cols_mc)
                q_dt = cut_to_cpp(var, cut_expr, cols_dt)

                marg_sb = rdf_sb.Filter(q_dt)
                acc_sb[label] = marg_sb if acc_sb.get(label) is None else acc_sb[label].Filter(q_dt)
                marg_mc = rdf_mc.Filter(q_mc)
                pass_mc = marg_mc.Count()
                acc_mc[label] = marg_mc if acc_mc.get(label) is None else acc_mc[label].Filter(q_mc)
                acc_dt[label] = (rdf_dt if acc_dt.get(label) is None else acc_dt[label]).Filter(q_dt)

                items.append({
                    "label": label, "cut": cut_expr,
                    "expression": applied_expression(var, config, cut_expr, cols_dt),
                    "pass_mc": pass_mc, "pass_sb": marg_sb.Count(),
                    "acc_mc": acc_mc[label].Count(), "acc_sb": acc_sb[label].Count(),
                    "acc_dt": acc_dt[label].Count(),
                })

            if not items and declared:
                continue

            entry = {"var": var, "items": items, "plot_cfg": [x_range, log_y, xlabel, title],
                     "hist_mc": None, "hist_sb": None}
            if self.make_plots:
                if x_range:
                    lo, hi = float(x_range[0]), float(x_range[1])
                    uid = next(_HIST_IDS)
                    entry["hist_mc"] = rdf_mc.Histo1D((f"h_eff_mc_{uid}", "", HIST_BINS, lo, hi), var)
                    if var in cols_dt:
                        entry["hist_sb"] = rdf_sb.Histo1D((f"h_eff_sb_{uid}", "", HIST_BINS, lo, hi), var)
                else:
                    print(f"[AVISO] '{var}' sem 'range' no YAML de cortes -- fica fora do grid de plots "
                          f"(o histograma e agendado com range fixo, sem passada extra nos dados).")
            booking["vars"].append(entry)
        return booking

    def finalize(self, booking):
        if booking is None:
            return None
        n_total_mc = int(booking["n_total_mc"].GetValue())
        n_total_dt = int(booking["n_total_dt"].GetValue())
        n_total_sb = int(booking["n_total_sb"].GetValue())
        if n_total_mc == 0 or n_total_dt == 0:
            print("[ERRO] DataFrames vazios. Abortando processamento.")
            return None

        results = {}
        best_cuts_to_save = {}
        self.hists = {}

        for entry in booking["vars"]:
            var = entry["var"]
            eff_metrics = []
            for it in entry["items"]:
                n_pass_mc = n_total_mc if it["pass_mc"] is None else int(it["pass_mc"].GetValue())
                n_acc_mc = int(it["acc_mc"].GetValue())
                n_pass_sb = int(it["pass_sb"].GetValue())
                n_acc_sb = int(it["acc_sb"].GetValue())
                n_acc_dt = int(it["acc_dt"].GetValue())
                eff_metrics.append({
                    "label": it["label"], "cut": it["cut"], "expression": it.get("expression"),
                    "eff_mc": float(n_pass_mc / n_total_mc) if n_total_mc > 0 else 0.0,
                    "eff_sb": float(n_pass_sb / n_total_sb) if n_total_sb > 0 else 0.0,
                    "acc_mc": float(n_acc_mc / n_total_mc) if n_total_mc > 0 else 0.0,
                    "acc_sb": float(n_acc_sb / n_total_sb) if n_total_sb > 0 else 0.0,
                    "n_total_mc": n_total_mc, "n_pass_mc": n_pass_mc, "n_acc_mc": n_acc_mc,
                    "n_total_sb": n_total_sb, "n_pass_sb": n_pass_sb, "n_acc_sb": n_acc_sb,
                    "n_total_dt": n_total_dt, "n_acc_dt": n_acc_dt,
                })

            results[var] = {"metrics": eff_metrics, "plot_cfg": entry["plot_cfg"]}
            run3_metric = next((m for m in eff_metrics if m["label"] == "RUN3"), None)
            if run3_metric is not None:
                x_range, log_y, xlabel, title = entry["plot_cfg"]
                best_cuts_to_save[var] = dict(run3_metric, range=x_range, log_y=log_y, xlabel=xlabel, title=title)

            if entry["hist_mc"] is not None:
                self.hists[var] = self._collect_hist(entry)

        if results:
            self._print_report(results)
            self._save_full_report(results)
            if self.make_plots:
                self.plot_grid(results)
                self._save_hists()
            self._save_final_yaml(best_cuts_to_save)

        return results, best_cuts_to_save

    @staticmethod
    def _collect_hist(entry):
        def counts(h):
            if h is None:
                return None
            th = h.GetValue()
            return [int(round(th.GetBinContent(i))) for i in range(1, th.GetNbinsX() + 1)]

        x_range = entry["plot_cfg"][0]
        return {"range": [float(x_range[0]), float(x_range[1])], "bins": HIST_BINS,
                "mc": counts(entry["hist_mc"]), "sb": counts(entry["hist_sb"])}

    def _print_report(self, results):
        all_labels = []
        for info in results.values():
            for m in info["metrics"]:
                if m["label"] not in all_labels:
                    all_labels.append(m["label"])
        all_labels.sort(key=lambda x: (x != "RUN3", x))

        for current_label in all_labels:
            print(f"\n{'='*20} TABELA DE EFICIENCIA: {current_label} {'='*20}")
            header = (f"{'VARIAVEL':<30} | {'ID':<8} | {'CORTE':<25} | {'EFF MC':<10} | "
                      f"{'EFF SB':<10} | {'ACC MC':<10} | {'ACC SB':<10}")
            print(header)
            print("-" * len(header))
            for var, info in results.items():
                for m in info["metrics"]:
                    if m["label"] == current_label:
                        print(f"{var[:30]:<30} | {m['label']:<8} | {m['cut'][:25]:<25} | "
                              f"{m['eff_mc']:>8.2%} | {m['eff_sb']:>8.2%} | "
                              f"{m['acc_mc']:>8.2%} | {m['acc_sb']:>8.2%}")

    def plot_grid(self, results, blacklisted_vars=None):
        """PDFs (2 x 3 paineis por pagina) a partir dos histogramas ja preenchidos (self.hists): MC de sinal em azul,
        sideband do dado em vermelho (normalizados) e o corte aplicado (RUN3) em linha vermelha tracejada."""
        import mplhep as hep

        blacklisted_vars = blacklisted_vars or []
        plot_vars = {v: info for v, info in results.items()
                     if v in self.hists and v not in blacklisted_vars and not v.startswith("VETO")}
        if not plot_vars:
            print("[AVISO] Nenhuma variavel restou para plotagem no grid.")
            return

        apply_lhcb_style()
        vars_list = list(plot_vars.items())
        for part, i in enumerate(range(0, len(vars_list), 6), start=1):
            chunk = vars_list[i:i + 6]
            pdf_path = os.path.join(self.out_dir, f"{self.base_name}_plots_part{part}.pdf")
            with PdfPages(pdf_path) as pdf:
                fig, axes = plt.subplots(2, 3, figsize=GRID_FIGSIZE)
                for ax, item in itertools.zip_longest(axes.ravel(), chunk):
                    if item is None:
                        fig.delaxes(ax)
                        continue
                    var, info = item
                    x_range, log_y, xlabel, _ = info["plot_cfg"]
                    h = self.hists[var]
                    edges = np.linspace(h["range"][0], h["range"][1], h["bins"] + 1)
                    width = edges[1] - edges[0]
                    mc = np.asarray(h["mc"], float)
                    hep.histplot(mc / max(mc.sum() * width, 1e-12), edges, ax=ax, histtype="step", color=COLORS["signal"],
                                 lw=3.5, label="signal (MC)")
                    top = mc.max() / max(mc.sum() * width, 1e-12)
                    if h["sb"] is not None:
                        sb = np.asarray(h["sb"], float)
                        hep.histplot(sb / max(sb.sum() * width, 1e-12), edges, ax=ax, histtype="step",
                                     color=COLORS["sideband"], lw=3.5, label="sideband (data)")
                        top = max(top, sb.max() / max(sb.sum() * width, 1e-12))
                    for m in info["metrics"]:
                        if m["label"] != "RUN3":
                            continue
                        for val in re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", re.sub(r"[A-Za-z_]\w*", " ", str(m["cut"]))):
                            ax.axvline(float(val), ls="--", color=COLORS["cut"], lw=4)
                        ax.plot([], [], ls="--", color=COLORS["cut"], lw=4,
                                label=f"cut: signal {m['eff_mc']:.1%}, sideband {m['eff_sb']:.1%}")
                    ax.set_xlabel(xlabel or var)
                    ax.set_ylabel("normalized")
                    apply_padded_xlim(ax, x_range)
                    if log_y:
                        ax.set_yscale("log")
                        ax.set_ylim(top * 1e-5, top * 60)
                    else:
                        ax.set_ylim(0, top * 1.45)
                    ax.legend(loc="upper right", fontsize=FS - 10)
                    header(ax, self.ch, fontsize=FS - 4)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
            print(f"--- Graficos ({i+1}-{i+len(chunk)}) salvos com sucesso em: {pdf_path} ---")

    def _save_hists(self):
        """Histogramas (MC e sideband, por variavel) dos plots -- o resumo final (step6) replota a partir daqui, sem
        reler o dataset de entrada da etapa (que nao e mais gravado)."""
        if not self.hists:
            return
        path = os.path.join(self.out_dir, f"{self.base_name}_hists.yaml")
        with open(path, "w") as f:
            yaml.dump(self.hists, f, default_flow_style=None, sort_keys=False)
        print(f"--- Histogramas dos plots salvos em: {path} ---")

    def _save_final_yaml(self, data):
        yaml_path = os.path.join(self.out_dir, self.filename)
        with open(yaml_path, "w") as f:
            yaml.dump(data, f, sort_keys=False)
        print(f"--- YAML de melhores cortes salvo com sucesso em: {yaml_path} ---")

    def _save_full_report(self, results):
        """Salva a tabela COMPLETA de eficiencia (TODOS os labels testados -- RUN3, RUN2, Test1, Test2, ..."""
        by_label = {}
        for var, info in results.items():
            for m in info["metrics"]:
                by_label.setdefault(m["label"], {})[var] = {
                    "cut": m["cut"], "expression": m.get("expression"), "eff_mc": m["eff_mc"], "eff_sb": m["eff_sb"],
                    "acc_mc": m["acc_mc"], "acc_sb": m["acc_sb"],
                    "n_total_mc": m["n_total_mc"], "n_pass_mc": m["n_pass_mc"], "n_acc_mc": m["n_acc_mc"],
                    "n_total_sb": m["n_total_sb"], "n_pass_sb": m["n_pass_sb"], "n_acc_sb": m["n_acc_sb"],
                }
        all_labels = sorted(by_label.keys(), key=lambda x: (x != "RUN3", x))

        yaml_path = os.path.join(self.out_dir, f"{self.base_name}_full_report.yaml")
        with open(yaml_path, "w") as f:
            yaml.dump(by_label, f, default_flow_style=False, sort_keys=False)
        print(f"--- Relatorio completo (todos os labels RUN3/RUN2/Test) salvo em: {yaml_path} ---")

        pdf_path = os.path.join(self.out_dir, f"{self.base_name}_full_report.pdf")
        with PdfPages(pdf_path) as pdf:
            for label in all_labels:
                rows = [
                    [var[:34], label, str(m["cut"])[:32],
                     f"{m['eff_mc']:.2%}", f"{m['eff_sb']:.2%}", f"{m['acc_mc']:.2%}", f"{m['acc_sb']:.2%}"]
                    for var, m in by_label[label].items()
                ]
                fig_h = max(2.2, 0.42 * len(rows) + 1.8)
                fig, ax = plt.subplots(figsize=(16, fig_h))
                ax.axis("off")
                ax.set_title(f"TABELA DE EFICIENCIA: {label}", fontsize=18, fontweight="bold", pad=18)
                tbl = ax.table(
                    cellText=rows,
                    colLabels=["VARIAVEL", "ID", "CORTE", "EFF MC", "EFF SB", "ACC MC", "ACC SB"],
                    loc="center", cellLoc="left",
                )
                tbl.auto_set_font_size(False)
                tbl.set_fontsize(11)
                tbl.scale(1.0, 1.6)
                tbl.auto_set_column_width(col=list(range(7)))
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
        print(f"--- Relatorio completo (PDF, tabela igual ao print) salvo em: {pdf_path} ---")
