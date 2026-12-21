# %%
import sys
sys.path.append("/Users/juanleite/Work/btohhh-run-3-analysis/")

# %%
from Scripts.Selection import *
from Scripts.utils import hhhMass_builder

# %%
def includeCrossFeedVars(df, channel):
    """"
    Includes the crossfeed variables CF
    """

    ret = None

    #PIPIPI
    if channel=="PIPIPI":
        #m23_KPI
        df = hhhMass_builder(
            df,
            "B_M23_MPIPIK_CF",
            [
                {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": f"{493.677}"},
                {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": f"{139.57039}"},
            ],
        )
        
        #m13_piK
        df = hhhMass_builder(
            df,
            "B_M13_MKPIPI_CF",
            [
                {"px": "p1_PX", "py": "p1_PY", "pz": "p1_PZ", "E": f"{493.677}"},
                {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": f"{139.57039}"},
            ],
        )

        ret = df

    elif channel=="KPIPI":
      
        #m23_pipi
        df = hhhMass_builder(
            df,
            "B_M23_MPIPIPI_CF",
            [
                {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": f"{139.57039}"},
                {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": f"{139.57039}"},
            ],
        )

        #m23_KK
        df = hhhMass_builder(
            df,
            "B_M23_MPIKK_CF",
            [
                {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": f"{493.677}"},
                {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": f"{493.677}"},
            ],
        )

        #m13_KPI
        df = hhhMass_builder(
            df,
            "B_M13_MPIKK_CF",
            [
                {"px": "p1_PX", "py": "p1_PY", "pz": "p1_PZ", "E": f"{493.677}"},
                {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": f"{139.57039}"},
            ],
        )

        ret = df

    elif channel=="KKK":
      
        #m23_KPI
        df = hhhMass_builder(
            df,
            "B_M23_MKKPI_CF",
            [
                {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": f"{493.677}"},
                {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": f"{139.57039}"},
            ],
        )

        df = hhhMass_builder(
            df,
            "B_M13_MKKPI_CF",
            [
                {"px": "p1_PX", "py": "p1_PY", "pz": "p1_PZ", "E": f"{493.677}"},
                {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": f"{139.57039}"},
            ],
        )

        ret=df
    else: 
        ret=df
    
    return ret

# %%
evttypes = {
    "PIPIPI": 12103009,
    "KPIPI": 12103029,
    "KPIK": 12103039,
    "KKK": 12103019,
    "PPPI": 12103052,
    "PPK": 12103042,
}

blocks = ["b"]

# %%
import os
if not os.path.exists("MC"):
    os.makedirs("MC")

# %%
available_datasets_mc = available_datasets["MC"]["2024"]
available_datasets_mc

# %%
#no sel


print("RUNNING NO SEL")
for b in available_datasets_mc.keys():
    for c in evttypes.items():
        print(f"running {c[0]} {b}")
        if b == 'block7':
            pol = "magdown"
        elif b== 'block8':
            pol = "magup" 
        df1 = open_ap_dataset_tuple("2024", b, tree_path="Turbo_BuToHHH/DecayTree", branches=["*"], address="local", channel=c[0],config="mc", evttype=c[1])
        df1 = includeCrossFeedVars(df1, c[0])
        writeToRoot(df1, [f"MC/BTo{c[0]}_MC_{b}_{pol}_nosel.root", "DecayTree"])

# %%
#loose sel

print("RUNNING  LOOSE SEL")
for b in available_datasets_mc.keys():
    for c in evttypes.items():
        print(f"running {c[0]} {b}")
        if b == 'block7':
            pol = "magdown"
        elif b== 'block8':
            pol = "magup" 
        df1 = open_ap_dataset_tuple("2024", b, tree_path="Turbo_BuToHHH/DecayTree", branches=["*"], address="local", channel=c[0],config="mc", evttype=c[1])
        df1 = includeCrossFeedVars(df1, c[0])
        df1 = filter_tuple(df1, [f"MC/BTo{c[0]}_MC_{b}_{pol}_loosesel.root", "DecayTree"], "../Cuts/BaseSel_BToHHH_loose.yaml", True)


# %%
#tight sel

print("RUNNING  TIGHT SEL")
for b in available_datasets_mc.keys():
    for c in evttypes.items():
        print(f"running {c[0]} {b}")
        if b == 'block7':
            pol = "magdown"
        elif b== 'block8':
            pol = "magup" 
        
        df1 = open_ap_dataset_tuple("2024", b, tree_path="Turbo_BuToHHH/DecayTree", branches=["*"], address="local", channel=c[0],config="mc", evttype=c[1])
        df1 = includeCrossFeedVars(df1, c[0])
        
        #it is needed to be able to apply the same tight selection yaml used for data
        if c[0]=="PIPIPI" :
            df1 = df1.Define("B_M13_MPIPIPI","B_M13")\
                     .Define("B_M23_MPIPIPI","B_M23")
        elif c[0]=="KPIPI":
            df1 = df1.Define("B_M13_MPIKPI","B_M13")\
                     .Define("B_M23_MPIKPI","B_M23")
        elif c[0]=="KPIK":
            df1 = df1.Define("B_M13_MKPIK","B_M13")\
                     .Define("B_M23_MKPIK","B_M23")
        elif c[0]=="KKK":
            df1 = df1.Define("B_M13_MKKK","B_M13")\
                     .Define("B_M23_MKKK","B_M23")
                    

        df1 = filter_tuple(df1, [f"MC/BTo{c[0]}_MC_{b}_{pol}_tightsel.root", "DecayTree"], f"../Cuts/BaseSel_BTo{c[0]}_Run2.yaml", True)


