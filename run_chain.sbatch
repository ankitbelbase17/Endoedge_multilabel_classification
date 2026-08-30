#!/bin/bash
#SBATCH --job-name=endoedge
#SBATCH --account=a0264
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --time=12:00:00
#SBATCH --output=/iopsstor/scratch/cscs/dthapa/EndoEdge/runs/slurm-%j.out
#SBATCH --requeue

# A compute node gives us the GPU exclusively. On the shared login nodes another
# user's process co-resident on the same GH200 pushes us into unified-memory
# paging, which turned 12 s steps into 30 min steps.

cd /iopsstor/scratch/cscs/dthapa/EndoEdge
export HF_HOME=/iopsstor/scratch/cscs/dthapa/hf_home
export HF_HUB_DISABLE_XET=1 WANDB_MODE=online
export TOKENIZERS_PARALLELISM=false
unset CUDA_VISIBLE_DEVICES RANK WORLD_SIZE LOCAL_RANK
export WANDB_API_KEY=$(cat /users/dthapa/.config/endoedge/wandb_api_key)

# The harness resumes each run from its newest checkpoint, so if the 12 h wall
# clock runs out, resubmitting this same script picks up where it stopped.
srun --unbuffered /iopsstor/scratch/cscs/dthapa/envs/endoedge_train/bin/python -u \
     scripts/harness.py --config configs/train_v2.yaml
