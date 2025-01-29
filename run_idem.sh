#!/bin/bash
#SBATCH --job-name=iDEM
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=16
#SBATCH --nodelist=g[016,018-023]
#SBATCH --time=0-06:00:00
#SBATCH --partition=koes_gpu
#SBATCH --mem=20G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=dap181@pitt.edu
#SBATCH --output=/net/pulsar/home/koes/dap181/slurm_scripts/logs/dem-dw4-4.out


############################
##       Environment      ##
############################
eval "$(micromamba shell hook --shell=bash)"
micromamba activate dem


############################
## Launch Training Script ##
############################
# seeds: [12345, 42, 2121992, 5151959, 4064]

echo "Launching training script..."
python /net/galaxy/home/koes/dap181/labspace/DEM/dem/train.py -m experiment=dw4_idem \
    trainer.max_epochs=1000 \
    seed=4064

echo "Training COMPLETE."
exit 0
