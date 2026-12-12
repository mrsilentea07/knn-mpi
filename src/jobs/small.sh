#!/bin/bash -l
# a first check on Aristotle: small personal set and mnist, all parts, against a direct search
#   cd src && sbatch jobs/small.sh
#SBATCH --job-name=small
#SBATCH --partition=rome
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out
source jobs/config.sh
export MPIR_CVAR_ASYNC_PROGRESS=1
for part in 1 2 3; do
  srun ./knn personal $part -a $AEM -n 20000 -v 100
  srun ./knn mnist $part -v 20
done
