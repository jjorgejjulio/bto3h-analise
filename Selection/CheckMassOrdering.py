import ROOT

def add_invariant_mass(df, new_name, particles):
    """
    Adiciona uma nova variável de massa invariante a um RDataFrame.

    Parameters
    ----------
    df : ROOT.RDataFrame
        O dataframe de entrada.
    new_name : str
        Nome da nova coluna (ex: "m_PIKK").
    particles : list of dict
        Lista de partículas, cada uma com:
        {
          "px": str,   # nome da branch com px
          "py": str,   # nome da branch com py
          "pz": str,   # nome da branch com pz
          "E":  str    # nome da branch com energia
        }

    Returns
    -------
    df_new : ROOT.RDataFrame
        O dataframe estendido com a coluna da massa invariante.
    """
    expr_parts = []
    for i, p in enumerate(particles):
        E = f"TMath::Sqrt({p['E']}*{p['E']} + {p['px']}*{p['px']} + {p['py']}*{p['py']} + {p['pz']}*{p['pz']})"
        expr_parts.append(
            f"ROOT::Math::PxPyPzEVector({p['px']}, {p['py']}, {p['pz']}, {E})"
        )
    # soma todos os 4-vetores
    expr_sum = " + ".join(expr_parts)
    # extrai a massa
    expr_mass = f"({expr_sum}).M()"

    return df.Define(new_name, expr_mass)


# ---------------------------
# Exemplo de uso
# ---------------------------

df = ROOT.RDataFrame("DecayTree", "BToHHH_sprucing2024c2_md_loosesel.root")

# Definir massa do decaimento PIKK (π + K + K)
df_new = add_invariant_mass(
    df,
    "PIKK",
    [
        {"px": "p1_PX", "py": "p1_PY", "pz": "p1_PZ", "E": "139.57039"},
        {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": "493.677"},
        {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": "493.677"},
    ],
)

df_new = add_invariant_mass(
    df_new,
    "KPIK",
    [
        {"px": "p1_PX", "py": "p1_PY", "pz": "p1_PZ", "E": "493.677"},
        {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": "139.57039"},
        {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": "493.677"},
    ],
)

df_new = add_invariant_mass(
    df_new,
    "KPIPI",
    [
        {"px": "p1_PX", "py": "p1_PY", "pz": "p1_PZ", "E": "493.677"},
        {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": "139.57039"},
        {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": "139.57039"},
    ],
)


df_new = add_invariant_mass(
    df_new,
    "PIKPI",
    [
        {"px": "p1_PX", "py": "p1_PY", "pz": "p1_PZ", "E": "139.57039"},
        {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": "493.677"},
        {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": "139.57039"},
    ],
)

c = ROOT.TCanvas("c")
h1 = df_new.Filter("p1_PROBNN_PI>0.7 & p2_PROBNN_K>0.4 & p3_PROBNN_K>0.4").Histo1D(("h_mPIKK", "Massa invariante PIKK", 100, 5000, 5500), "PIKK")
h2 = df_new.Filter("p1_PROBNN_K>0.4 & p2_PROBNN_PI>0.7 & p3_PROBNN_K>0.4").Histo1D(("h_mKPIK", "Massa invarianteKPIK", 100, 5000, 5500), "KPIK")
h2.Draw()
h1.Draw("same")
h2.SetLineColor(2)

leg = ROOT.TLegend()
leg.AddEntry(h1.GetPtr(),"MPIKK")
leg.AddEntry(h2.GetPtr(),"MKPIK")
leg.Draw()
c.Draw()


c1 = ROOT.TCanvas("c1")
h3 = df_new.Filter("p1_PROBNN_K>0.2 & p2_PROBNN_PI>0.25 & p3_PROBNN_PI>0.25").Histo1D(("h_mKPIPI", " ", 100, 5000, 5500), "KPIPI")
h4 = df_new.Filter("p1_PROBNN_PI>0.25 & p2_PROBNN_K>0.2 & p3_PROBNN_PI>0.25").Histo1D(("h_mPIKPI", " ", 100, 5000, 5500), "PIKPI")
h4.Draw()
h3.Draw("same")
h4.SetLineColor(2)

leg2 = ROOT.TLegend()
leg2.AddEntry(h3.GetPtr(),"MKPIPI")
leg2.AddEntry(h4.GetPtr(),"MPIKPI")
leg2.Draw()
c1.Draw()
