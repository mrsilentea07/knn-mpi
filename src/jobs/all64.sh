#!/bin/bash -l
# all three parts on mnist, sift1m and personal: 64 processes x 2 cores, progress thread on
#   cd src && sbatch jobs/all64.sh
#SBATCH --job-name=all64
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:40:00
#SBATCH --output=%x-%j.out
source jobs/config.sh
export MPIR_CVAR_ASYNC_PROGRESS=1
for part in 1 2 3; do
  srun ./knn personal $part -a $AEM -o $OUT/knn-personal-p$part.mat
  srun ./knn mnist    $part -o $OUT/knn-mnist-p$part.mat
  srun ./knn sift1m   $part
done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
