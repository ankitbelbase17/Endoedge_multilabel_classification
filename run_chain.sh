#!/bin/bash
cd /iopsstor/scratch/cscs/dthapa/EndoEdge
export HF_HOME=/iopsstor/scratch/cscs/dthapa/hf_home
export HF_HUB_DISABLE_XET=1 WANDB_MODE=online
export TOKENIZERS_PARALLELISM=false
unset CUDA_VISIBLE_DEVICES RANK WORLD_SIZE LOCAL_RANK
exec /iopsstor/scratch/cscs/dthapa/envs/endoedge_train/bin/python -u \
     scripts/harness.py --config configs/train_v2.yaml
