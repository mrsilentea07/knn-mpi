#!/bin/bash -l
# Part 3 on personal, 64 processes x 2 cores, five times: how much do the times vary?
#   cd src && sbatch jobs/repeat.sh
#SBATCH --job-name=repeat
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
source jobs/config.sh
export MPIR_CVAR_ASYNC_PROGRESS=1
for i in 1 2 3 4 5; do srun ./knn personal 3 -a $AEM; done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
