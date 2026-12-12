# sourced by every job script (run sbatch from src/, so this path works)
AEM=0                      # <-- put your AEM here
OUT=$SCRATCH               # outputs (.mat) go here, not in the repository
source /mnt/apps/share/pds-data/sw/env.sh
if [ "$AEM" = 0 ]; then echo "set AEM in jobs/config.sh"; exit 1; fi
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST: $SLURM_NTASKS tasks x $SLURM_CPUS_PER_TASK cpus"
