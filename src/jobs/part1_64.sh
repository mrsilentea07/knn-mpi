#!/bin/bash -l
# Part 1 on personal, 64 processes x 2 cores, progress thread on and off;
# for each: overlap (the real run), sync (no overlap), compute alone, communication alone
#   cd src && sbatch jobs/part1_64.sh
#SBATCH --job-name=part1-64
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
source jobs/config.sh
for th in 1 0; do
  export MPIR_CVAR_ASYNC_PROGRESS=$th
  for mode in overlap sync compute comm; do srun ./knn personal 1 -a $AEM -m $mode; done
done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
