#!/bin/bash
# DPS grad_term_weight sweep on DDIM (eta=0.2, T=50) for random inpainting
# Purpose: find the right DPS hyperparameter for fair DDIM comparison

export DATA_ROOT=$(pwd)/data
export CUDA_VISIBLE_DEVICES=1

SMOKE=10
BATCH=5
CKPT_ROOT=$(pwd)/ckpts

for gw in 0.01 0.1 0.5 1.0 5.0 10.0; do
    echo "=== DPS grad_weight=${gw} ==="

    RANDOM_PORT=$((8000 + RANDOM % 1000))
    python main.py \
        --config-name=ffhq256_uncond diffusion=ddpm classifier=none \
        algo=dps algo.eta=0.2 algo.sigma_y=0.005 \
        algo.grad_term_weight=$gw \
        deg=in2_random deg.mask_prob=0.9 deg.mask_count=1000 \
        loader=imagenet256_ddrm loader.batch_size=$BATCH loader.num_workers=0 \
        dist.num_processes_per_node=1 dist.port=$RANDOM_PORT \
        exp.t_start=0 exp.t_end=500 exp.num_steps=50 \
        exp.seed=0 exp.stride=ddpm_uniform \
        exp.root=$DATA_ROOT/exps/ffhq/dps_sweep/rand_inp \
        exp.name=samples exp.ckpt_root=$CKPT_ROOT \
        exp.samples_root="dps_gw${gw}_eta0.2_steps50" \
        exp.overwrite=True exp.use_wandb=False \
        exp.save_ori=True exp.save_deg=True \
        exp.smoke_test=$SMOKE
done

echo "=== Sweep done ==="
