# How to Use It

It is recommended to start by creating a separate Python environment.

```bash
python -m venv ~/b2hhh
source ~/b2hhh/bin/activate

export PYTHONPATH="path_to_git_folder:$PYTHONPATH"

git clone ssh://git@gitlab.cern.ch:7999/LHCb-BnoC/btohhh-run-3-analysis.git
cd btohhh-run-3-analysis

pip install -r .requirements.txt

# If PyROOT is not importing inside the environment, please run:
source path_to_root_folder/bin/thisroot.sh
```

If you are using the LXPLUS , Focus 1000, INCT-OpenStack, you just need to do:

```bash
cvmfs_config probe lhcb.cern.ch #INCT-OpenStack and Focus1000 only
source  /cvmfs/lhcb.cern.ch/lib/LbEnv
lb-conda default

export PYTHONPATH="path_to_git_folder:$PYTHONPATH"

pip install "dask[complete]"
```

## Snakemake

Snakemake is a powerful workflow management system designed for reproducible and scalable data analysis. It allows you to define workflows as rules, specifying input, output, and dependencies for each step. Snakemake automatically determines the execution order of tasks and supports parallel execution to optimize performance. It integrates seamlessly with cluster environments, making it suitable for large-scale analyses. To execute a workflow, use the command `snakemake --cores <n>`, where `<n>` is the number of CPU cores to use.

link to the lhcb snakemake tutorial: https://hsf-training.github.io/analysis-essentials/snakemake/README.html#documentation-and-environments

## First example: Appling loose selection to all BuToHHH large samples and after apply a selection per channel

If you don't want to use dask cluster, do:

```bash
python Selection/RunAllSelecion.py
```

you can also run snakemake through terminal.

```bash
snakemake --cores=5 all
```

and you can produce a especific output doing

```bash
snakemake --cores=5 output 
```

output here can be, for example, `output/sprucing2024c2_md/BToKKK_sprucing2024c2_md_run2sel.root`.