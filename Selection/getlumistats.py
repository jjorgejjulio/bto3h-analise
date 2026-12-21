""""
This script runs a selection on an AP dataset and saves the output to a ROOT file.
"""

from Scripts.Selection import *
import yaml
import os
import subprocess
#open yaml as dict
with open("../Scripts/config.yaml", "r") as file:
    file = yaml.load(file, Loader=yaml.FullLoader)
    available_datasets = file['dataset']

## \brief Main function to run the selection on a dataset.
#  \details This function parses command-line arguments, loads the dataset, applies the selection, and optionally saves the output to a ROOT file.
#  \return The filtered ROOT.RDataFrame object.
def RunGetLumiStats():
    ## \brief Parse command-line arguments.
    #  \arg --address Address of the Dask scheduler (default: "local").
    #  \arg --year Year of the dataset (e.g., "2024" or "2025") (default: "2024").
    #  \arg --campaign Campaign of the dataset (default: "sprucing2024c2_md").
    #  \arg --tree_path Path to the tree within the dataset files (default: "Turbo_BuToKpKpKm/DecayTree").
    #  \arg --branches List of branches to include (default: ["*"]).
    #  \arg --range Number of events to load (default: 10000).
    #  \arg --selection_yaml Path to the YAML file containing the selection criteria (default: "Selections/BaseSel_BToKKK_tight.yaml").
    #  \arg --output Output ROOT file and tree path (default: ['./output.root', 'DecayTree']).
    #  \arg --save_to_disk Whether to save the output to disk (default: False).
    # parser = argparse.ArgumentParser(description="Run selection on dataset")
    # parser.add_argument("--address", type=str, default="local", help="Address of Dask scheduler (None = local)")
    # parser.add_argument('--year', type=str, default='2024', help='Year of the dataset (e.g., "2024" or "2025")')
    # parser.add_argument('--campaign', type=str, default='sprucing2024c2_md', help='Campaign of the dataset')
    # parser.add_argument('--tree_path', type=str, default='Turbo_BuToKpKpKm/DecayTree', help='Path to the tree within the dataset files')
    # parser.add_argument('--branches', nargs='*', default=['*'], help='List of branches to be included')
    # parser.add_argument('--range', type=int, default=10000, help='Number of events to be loaded')
    # parser.add_argument('--selection_yaml', type=str, default='Selections/BaseSel_BToKKK_tight.yaml', help='Path to the selection YAML file')
    # parser.add_argument('--output', nargs=2, default=['./output.root','DecayTree'], help='Output ROOT file and tree path')
    # parser.add_argument('--save_to_disk', action='store_true', help='Whether to save the output to disk')
    # args = parser.parse_args()

    ## \brief Load the dataset and apply the selection.
    #  \details Uses the `open_ap_dataset_tuple` function to load the dataset and the `filter_tuple` function to apply the selection.
    #  \param args Command-line arguments parsed by argparse.
    #  \return The filtered ROOT.RDataFrame object.

    # if args.range == -1:
    #     #get nprocs
    #     import multiprocessing
    #     nprocs = multiprocessing.cpu_count()
    #     ROOT.EnableImplicitMT(nprocs-1)  # Enable multi-threading if no range limit is set

    if not os.path.exists("LumiLogs"):
        os.makedirs("LumiLogs")

    script = os.path.relpath(
    "../../extern/lumi_calib/get_lumi.py"
    )

    years = ['2024','2025']
    for y in years:
        dataset_names = available_datasets[y]
        pfns_dict = get_pfns_dict(names=dataset_names, wg="bnoc", ana="cbpf_hhh", datatype=y)
        campaigns = list(pfns_dict.keys())
        #let's get one path to get the basename path
        for c in campaigns:
            input_path = pfns_dict[c][0]
            cleaned_path = input_path.replace("root://eoslhcb.cern.ch/", "")
            file_name = os.path.dirname(cleaned_path)
            print(f"Running Campaign {c}..")
            
            with open(f"LumiLogs/{c}_lumi.txt", "w") as f:
                import sys
                subprocess.run([sys.executable, script, "-p", file_name, "-v","-e"],
                            stdout=f,stderr=subprocess.STDOUT)
                
            #os.system(f"python ../../extern/lumi_calib/get_lumi.py -p {file_name} -v -e")

    # for pfn in list(pfns_dict.items())[1]:
    #     print(pfn)
    #     os.system(f"python ../../extern/lumi_calib/get_lumi.py -p {pfn} -v -e")


RunGetLumiStats()
