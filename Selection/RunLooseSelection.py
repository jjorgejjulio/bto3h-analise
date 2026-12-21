""""
This script runs a selection on an AP dataset and saves the output to a ROOT file.
"""

from Scripts.Selection import *
from Scripts.utils import hhhMass_builder


def includeCorrectedMasses(df, mass_values, mass_labels):
    """"
    Includes corrected invariant masses in the dataframe based on provided mass hypotheses for
    BuToKPIK and BuToKPIPI decays.
    """

    m = [str(x) for x in mass_values]
    ml = mass_labels

    df = hhhMass_builder(
        df,
        f"{ml[0]}",
        [
            {"px": "p1_PX", "py": "p1_PY", "pz": "p1_PZ", "E": f"{m[0]}"},
            {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": f"{m[1]}"},
            {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": f"{m[2]}"},
        ],
    )


    df = hhhMass_builder(
        df,
         f"{ml[1]}",
        [
            {"px": "p1_PX", "py": "p1_PY", "pz": "p1_PZ", "E": f"{m[0]}"},
            {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": f"{m[1]}"},
        ],
    )

    df = hhhMass_builder(
        df,
         f"{ml[2]}",
        [
            {"px": "p1_PX", "py": "p1_PY", "pz": "p1_PZ", "E": f"{m[0]}"},
            {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": f"{m[2]}"},
        ],
    )

    df = hhhMass_builder(
        df,
         f"{ml[3]}",
        [
            {"px": "p2_PX", "py": "p2_PY", "pz": "p2_PZ", "E": f"{m[1]}"},
            {"px": "p3_PX", "py": "p3_PY", "pz": "p3_PZ", "E": f"{m[2]}"},
        ],
    )
    return df


def includeCorrectedDTFMasses(df, mass_values, mass_labels):
    """"
    Includes corrected invariant DTF masses in the dataframe based on provided mass hypotheses.
    """

    m = [str(x) for x in mass_values]
    ml = mass_labels

    df = hhhMass_builder(
        df,
        f"{ml[0]}",
        [
            {"px": "p1_DTF_BESTPV_PX", "py": "p1_DTF_BESTPV_PY", "pz": "p1_DTF_BESTPV_PZ", "E": f"{m[0]}"},
            {"px": "p2_DTF_BESTPV_PX", "py": "p2_DTF_BESTPV_PY", "pz": "p2_DTF_BESTPV_PZ", "E": f"{m[1]}"},
            {"px": "p3_DTF_BESTPV_PX", "py": "p3_DTF_BESTPV_PY", "pz": "p3_DTF_BESTPV_PZ", "E": f"{m[2]}"},
        ],
    )


    df = hhhMass_builder(
        df,
         f"{ml[1]}",
        [
            {"px": "p1_DTF_BESTPV_PX", "py": "p1_DTF_BESTPV_PY", "pz": "p1_DTF_BESTPV_PZ", "E": f"{m[0]}"},
            {"px": "p2_DTF_BESTPV_PX", "py": "p2_DTF_BESTPV_PY", "pz": "p2_DTF_BESTPV_PZ", "E": f"{m[1]}"},
        ],
    )

    df = hhhMass_builder(
        df,
         f"{ml[2]}",
        [
            {"px": "p1_DTF_BESTPV_PX", "py": "p1_DTF_BESTPV_PY", "pz": "p1_DTF_BESTPV_PZ", "E": f"{m[0]}"},
            {"px": "p3_DTF_BESTPV_PX", "py": "p3_DTF_BESTPV_PY", "pz": "p3_DTF_BESTPV_PZ", "E": f"{m[2]}"},
        ],
    )

    df = hhhMass_builder(
        df,
         f"{ml[3]}",
        [
            {"px": "p2_DTF_BESTPV_PX", "py": "p2_DTF_BESTPV_PY", "pz": "p2_DTF_BESTPV_PZ", "E": f"{m[1]}"},
            {"px": "p3_DTF_BESTPV_PX", "py": "p3_DTF_BESTPV_PY", "pz": "p3_DTF_BESTPV_PZ", "E": f"{m[2]}"},
        ],
    )
    return df

## \brief Main function to run the selection on a dataset.
#  \details This function parses command-line arguments, loads the dataset, applies the selection, and optionally saves the output to a ROOT file.
#  \return The filtered ROOT.RDataFrame object.
def RunFirstSelection():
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
    parser = argparse.ArgumentParser(description="Run selection on dataset")
    parser.add_argument("--address", type=str, default="local", help="Address of Dask scheduler (None = local)")
    parser.add_argument('--input_type', type=str, default='Data', help='Type of input dataset (Data or MC)')
    parser.add_argument('--year', type=str, default='2024', help='Year of the dataset (e.g., "2024" or "2025")')
    parser.add_argument('--campaign', type=str, default='sprucing2024c2_md', help='Campaign of the dataset')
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

    # if args.input_type == "MC":
    #     tree_path = "Turbo_BuToHHH/DecayTree"

    if args.range == -1:
        #get nprocs
        import multiprocessing
        nprocs = multiprocessing.cpu_count()
        ROOT.EnableImplicitMT(nprocs-1)  # Enable multi-threading if no range limit is set
    
    # NOTE! you will see a lot of try because PPH sample is not available for all 2024 campaigns, only spcrucing2024c3 and later

    try: 
        tree_path_1 = "Turbo_BuToKpKpKm/DecayTree"
        tree_path_2 = "Turbo_BuToPpPmKp/DecayTree"
        df1 = open_ap_dataset_tuple(args.year, args.campaign, tree_path=tree_path_1, branches=args.branches, range=args.range, address=args.address)
        df2 = open_ap_dataset_tuple(args.year, args.campaign, tree_path=tree_path_2, branches=args.branches, range=args.range, address=args.address)

    except:
        tree_path_1 = "Turbo_BuToKpKpKm/DecayTree"
        df1 = open_ap_dataset_tuple(args.year, args.campaign, tree_path=tree_path_1, branches=args.branches, range=args.range, address=args.address)
   

    if args.input_type == "Data":

        #We need to replace the invariant mass from (KPIPI,KKPI) -> (KPIPI,KPIK) , since the mass hypothesis made in the production is wrong.
        channels_HHH=[
            ["KPIK",[493.677, 139.57039, 493.677], ["B_MKPIK","B_M12_MKPIK","B_M13_MKPIK","B_M23_MKPIK"]],
            ["KPIPI",[139.57039, 493.677, 139.57039], ["B_MPIKPI","B_M12_MPIKPI","B_M13_MPIKPI","B_M23_MPIKPI"]],
        ]
     
        for c in channels_HHH:
            channel = c[0]
            mass_values = c[1]
            mass_labels = c[2]

            df1 = includeCorrectedMasses(df1, mass_values, mass_labels)
            # ammend DTF_BESTPV to mass_labels
            mass_labels_dtf = [ label+"_DTF_BESTPV" for label in mass_labels]

            df1 = includeCorrectedDTFMasses(df1, mass_values, mass_labels_dtf)


        try:
            df1 = filter_tuple(df1, args.output, args.selection_yaml,False)
            df2 = filter_tuple(df2, args.output, args.selection_yaml, False)

            #save to the same root file but different trees
            if args.save_to_disk:
                # I had to declare a C++ function to be able to write two trees to the same root file
                # it's not possible to do it directly in python I think
                ROOT.gInterpreter.Declare("""
                    void write(ROOT::RDF::RNode &df1, ROOT::RDF::RNode &df2, const char* tree_path_1, const char* tree_path_2, const char* output) {
                        ROOT::RDF::RSnapshotOptions opts;
                        opts.fOverwriteIfExists = true;
                        opts.fMode = "recreate"; // first call should recreate the file

                        df2.Snapshot(tree_path_2, output, "", opts);

                        opts.fMode = "update";   // now switch to update
                        df1.Snapshot(tree_path_1, output, "", opts);
                        
                    }
                """)

                ROOT.write(ROOT.RDF.AsRNode(df1), ROOT.RDF.AsRNode(df2), tree_path_1, tree_path_2, args.output[0])
            
        except:
            df1 = filter_tuple(df1, [args.output[0], tree_path_1], args.selection_yaml, args.save_to_disk)

        return 1
    else:
        print("MC selection not implemented yet")
        return -1

RunFirstSelection()
