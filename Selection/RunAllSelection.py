from snakemake import snakemake
import os
import shutil

try:

    success = snakemake(
        snakefile="snakefile",
        cores=5,                       # number of cores
        workdir=".",                   # working directory
        use_conda=False,                # if you need conda envs
        keepgoing=False,               # continue on errors
        printshellcmds=True,           # show commands
        config={"TMPDIR": "scratch/tmp"}  # pass configs
    )
        

except Exception as e:
    print("Error during snakemake execution:", e)
    
# finally:
#     # opcional: remover a pasta temporária depois
#     shutil.rmtree("scratch/tmp", ignore_errors=True)
#     print("Pasta temporária removida:", "scratch/tmp")