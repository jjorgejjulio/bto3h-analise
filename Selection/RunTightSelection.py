""""
This script runs a selection on an AP dataset and saves the output to a ROOT file.
"""

from Scripts.Selection import *
from Scripts.utils import hhhMass_builder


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




## \brief Executa a seleção de canal em um dataset.
#
# Esta função:
#  - Lê argumentos da linha de comando.
#  - Carrega o dataset ROOT especificado.
#  - Aplica critérios de seleção definidos em um arquivo YAML.
#  - Salva opcionalmente o resultado em disco.
#
# \param address Endereço do Dask scheduler (default: "local").
# \param input Caminho do arquivo ROOT de entrada.
# \param tree_path Caminho da árvore dentro do arquivo ROOT.
# \param branches Lista de branches a serem incluídos.
# \param range Número de eventos a serem carregados.
# \param selection_yaml Caminho do arquivo YAML com os critérios de seleção.
# \param output Lista com [arquivo ROOT de saída, nome da árvore].
# \param save_to_disk Se verdadeiro, salva o resultado em disco.
# \return Objeto ROOT.RDataFrame filtrado.
def RunChannelSelection():
    ## \brief Parse command-line arguments.
    #  \arg --address Address of the Dask scheduler (default: "local").
    #  \arg --tree_path Path to the tree within the dataset files (default: "Turbo_BuToKpKpKm/DecayTree").
    #  \arg --branches List of branches to include (default: ["*"]).
    #  \arg --range Number of events to load (default: 10000).
    #  \arg --selection_yaml Path to the YAML file containing the selection criteria (default: "Selections/BaseSel_BToKKK_tight.yaml").
    #  \arg --output Output ROOT file and tree path (default: ['./output.root', 'DecayTree']).
    #  \arg --save_to_disk Whether to save the output to disk (default: False).
    parser = argparse.ArgumentParser(description="Run selection on dataset")
    parser.add_argument("--address", type=str, default="local", help="Address of Dask scheduler (None = local)")
    parser.add_argument('--channel', type=str, default='KpKpKm', help='Decay channel to be processed (KpKpKm or PpPmKp)')
    parser.add_argument('--input', type=str, default="input.root", help='List of input dataset files')
    parser.add_argument('--branches', nargs='*', default=['*'], help='List of branches to be included')
    parser.add_argument('--range', type=int, default=10000, help='Number of events to be loaded')
    parser.add_argument('--selection_yaml', type=str, default='Selections/BaseSel_BToKKK_tight.yaml', help='Path to the selection YAML file')
    parser.add_argument('--output', nargs=2, default=['./output.root','DecayTree'], help='Output ROOT file and tree path')
    parser.add_argument('--save_to_disk', action='store_true', help='Whether to save the output to disk')
    args = parser.parse_args()

    ## \brief Load the dataset and apply the selection.
    #  \details Uses the `open_ap_dataset_tuple` function to load the dataset and the `filter_tuple` function to apply the selection.
    #  \param args Command-line arguments parsed by argparse.
    #  \return The filtered ROOT.RDataFrame object.
    if args.range == -1:
        import multiprocessing
        nprocs = multiprocessing.cpu_count()
        ROOT.EnableImplicitMT(nprocs-1)  # Enable multi-threading if no range limit is set
    
    #print(args.output[1])
    df = open_dataset_tuple(args.input, args.output[1], branches=args.branches, range=args.range, address=args.address)
    df = includeCrossFeedVars(df, args.channel)
    df = filter_tuple(df, args.output, args.selection_yaml, args.save_to_disk)

    return 1

RunChannelSelection()
