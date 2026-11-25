#!/bin/bash -l
# Análisis sin GPU sobre las predicciones guardadas (CHG-011): bootstrap, barrido de umbrales.
# Partición debug (1 h máx.): son análisis cortos y standard estimaba arrancar el 01/12 (CHG-011).
# Los argumentos son el comando, que corre dentro del .venv:
#   sbatch --job-name=CMP slurm/cpu.sbatch tools/compare.py EXP-001_yolo11n EXP-002_yolo11s
#   sbatch --job-name=EXP-008 slurm/cpu.sbatch tools/infer_sweep.py EXP-002_yolo11s
#SBATCH --job-name=xview_cpu
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/home/y404/y404034/image-detection
#SBATCH --output=experiments/logs/%x-%j.out

module purge
module load apps/2021 Python/3.13.5-GCCcore-14.3.0
source .venv/bin/activate
source slurm/env.sh

echo "host=$(hostname) job=$SLURM_JOB_ID commit=$(git rev-parse --short HEAD) start=$(date -Is)"
echo "cmd: python $*"
srun python "$@"
status=$?
echo "end=$(date -Is) exit=$status"
exit $status
