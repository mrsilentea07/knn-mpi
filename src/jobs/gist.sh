#!/bin/bash -l
# Part 3 on gist1m, once, when everything else is correct and fast
#   cd src && sbatch jobs/gist.sh
#SBATCH --job-name=gist
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
source jobs/config.sh
export MPIR_CVAR_ASYNC_PROGRESS=1
srun ./knn gist1m 3 -o $OUT/knn-gist1m-p3.mat
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
