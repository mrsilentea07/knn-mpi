#!/bin/bash -l
# all three parts on personal as p grows; give p on the command line:
#   cd src && for p in 8 16 32 64; do sbatch --ntasks=$p jobs/scaling.sh; done
#SBATCH --job-name=scaling
#SBATCH --partition=rome
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:25:00
#SBATCH --output=%x-%j.out
source jobs/config.sh
export MPIR_CVAR_ASYNC_PROGRESS=1
for part in 1 2 3; do srun ./knn personal $part -a $AEM; done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
