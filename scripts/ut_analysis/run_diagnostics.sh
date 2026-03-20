#!/bin/bash
# u_t diagnostics: norms, JVP, cosine similarity, temporal diff, warm start
# Fast runs: SMOKE=2 (10 images) — just enough to get diagnostic traces
set -eo pipefail

export DATA_ROOT=$(pwd)/data
export CUDA_VISIBLE_DEVICES=1

SMOKE=1
BATCH=1
WORKERS=0
NGPU=1
CKPT_ROOT=$(pwd)/ckpts

EXP_ROOT=$DATA_ROOT/exps/ut_analysis

run_diag() {
    local task=$1 config=$2 loader=$3 deg_name=$4 deg_args=$5
    local init=$6 variant=$7
    local w_score=$8 w_control=$9 M=${10} eta=${11} t_end=${12} w_terminal=${13} gamma=${14}

    local samples_root="${task}_${variant}"
    local RANDOM_PORT=$((8000 + RANDOM % 1000))

    echo "=== ${task} / ${variant} (init=${init}) ==="

    python main.py \
        --config-name=$config diffusion=ddpm classifier=none \
        algo=ndtm algo.denoise=False algo.M=$M algo.sigma_y=0.005 \
        algo.u_lr=0.01 algo.u_lr_scheduler=linear algo.eta=$eta \
        algo.w_terminal=$w_terminal algo.w_score=$w_score algo.w_control=$w_control \
        algo.loss_type=proxy \
        algo.init_xT=guided algo.init_control=$init \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=$gamma \
        deg=$deg_name $deg_args \
        loader=$loader loader.batch_size=$BATCH loader.num_workers=$WORKERS \
        dist.num_processes_per_node=$NGPU dist.port=$RANDOM_PORT \
        exp.t_start=0 exp.t_end=$t_end exp.num_steps=50 \
        exp.seed=0 exp.stride=ddpm_uniform \
        exp.root=$EXP_ROOT exp.name=samples exp.ckpt_root=$CKPT_ROOT \
        "exp.samples_root=$samples_root" exp.overwrite=True \
        exp.use_wandb=False exp.save_ori=True exp.save_deg=True \
        exp.smoke_test=$SMOKE
}

# ============================================================
# Super-resolution x4 on FFHQ (paper uses regularization here)
# ============================================================
# Paper settings: cold start (init_control=zero)
run_diag superres ffhq256_uncond imagenet256_ddrm superres "deg.factor=4" \
    zero cold_start \
    ddim ddim 5 0.7 400 50.0 1.0

# Warm start (init_control=causal-zero)
run_diag superres ffhq256_uncond imagenet256_ddrm superres "deg.factor=4" \
    causal-zero warm_start \
    ddim ddim 5 0.7 400 50.0 1.0

# No regularization cold start
run_diag superres ffhq256_uncond imagenet256_ddrm superres "deg.factor=4" \
    zero no_reg \
    zero zero 5 0.7 400 50.0 1.0

# No regularization warm start
run_diag superres ffhq256_uncond imagenet256_ddrm superres "deg.factor=4" \
    causal-zero no_reg_warm \
    zero zero 5 0.7 400 50.0 1.0

# ============================================================
# Random inpainting on FFHQ (paper uses NO regularization)
# ============================================================
# Paper settings: cold start
run_diag rand_inp ffhq256_uncond imagenet256_ddrm random_inp "" \
    zero cold_start \
    zero zero 2 0.2 500 50.0 1.0

# Warm start
run_diag rand_inp ffhq256_uncond imagenet256_ddrm random_inp "" \
    causal-zero warm_start \
    zero zero 2 0.2 500 50.0 1.0

echo "=== All diagnostics done ==="
