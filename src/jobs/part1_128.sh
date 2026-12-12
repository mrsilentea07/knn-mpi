#!/bin/bash -l
# Part 1 on personal, the same 128 cores as 128 processes x 1 core, no progress thread
#   cd src && sbatch jobs/part1_128.sh
#SBATCH --job-name=part1-128
#SBATCH --partition=rome
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
source jobs/config.sh
export MPIR_CVAR_ASYNC_PROGRESS=0
for mode in overlap sync compute comm; do srun ./knn personal 1 -a $AEM -m $mode; done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
