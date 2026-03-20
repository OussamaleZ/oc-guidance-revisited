#!/bin/bash
# 5C Corrected formula: super-resolution x4 on FFHQ
# Paper uses w_score=ddim, w_control=ddim, w_terminal=50.0, M=5, eta=0.7, gamma=1.0, t_end=400
# We test: paper weights, corrected weights, no reg, direct KL
set -eo pipefail

export DATA_ROOT=$(pwd)/data
export CUDA_VISIBLE_DEVICES=1

SMOKE=10
BATCH=5
WORKERS=0
NGPU=1
CKPT_ROOT=$(pwd)/ckpts
CONFIG=ffhq256_uncond
LOADER=imagenet256_ddrm

# Paper's super-res settings
M=5
eta=0.7
gamma=1.0
t_end=400
diffusion_steps=50
w_terminal=50.0

EXP_ROOT=$DATA_ROOT/exps/ffhq/corrected/superres

run_variant() {
    local variant_name=$1 w_score=$2 w_control=$3 loss_type=$4

    samples_root="ndtm_${variant_name}"

    RANDOM_PORT=$((8000 + RANDOM % 1000))
    echo "=== Super-res: ${variant_name} ==="

    python main.py \
        --config-name=$CONFIG diffusion=ddpm classifier=none \
        algo=ndtm algo.denoise=False algo.M=$M algo.sigma_y=0.005 \
        algo.u_lr=0.01 algo.u_lr_scheduler=linear algo.eta=$eta \
        algo.w_terminal=$w_terminal algo.w_score=$w_score algo.w_control=$w_control \
        algo.loss_type=$loss_type \
        algo.init_xT=guided algo.init_control=zero \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=$gamma \
        deg=superres deg.factor=4 \
        loader=$LOADER loader.batch_size=$BATCH loader.num_workers=$WORKERS \
        dist.num_processes_per_node=$NGPU dist.port=$RANDOM_PORT \
        exp.t_start=0 exp.t_end=$t_end exp.num_steps=$diffusion_steps \
        exp.seed=0 exp.stride=ddpm_uniform \
        exp.root=$EXP_ROOT exp.name=samples exp.ckpt_root=$CKPT_ROOT \
        "exp.samples_root=$samples_root" exp.overwrite=True \
        exp.use_wandb=False exp.save_ori=True exp.save_deg=True \
        exp.smoke_test=$SMOKE
}

echo "--- Paper weights (ddim) ---"
run_variant "paper_ddim_weights" ddim ddim proxy

echo "--- Corrected weights (ddim/sigma^2) ---"
run_variant "corrected_ddim_weights" ddim_corrected ddim_corrected proxy

echo "--- No regularization ---"
run_variant "no_reg" zero zero proxy

echo "--- Direct KL loss ---"
run_variant "direct_kl" zero zero direct

echo "=== Super-res comparison done ==="
