#!/bin/bash
# Run all required experiments with 50 images each (~2 min per experiment)
set -eo pipefail

export DATA_ROOT=$(pwd)/data
export CUDA_VISIBLE_DEVICES=1

SMOKE=10       # 10 batches × 5 = 50 images
BATCH=5
WORKERS=0
NGPU=1
CKPT_ROOT=$(pwd)/ckpts
CONFIG=ffhq256_uncond
LOADER=imagenet256_ddrm

run_ndtm() {
    local exp_root=$1 samples_root=$2 deg=$3 eta=$4 t_end=$5 steps=$6
    local M=${7:-2} gamma=${8:-4.0} w_score=${9:-zero} w_control=${10:-zero}
    local loss_type=${11:-proxy}
    shift 11 2>/dev/null || true
    # Extra deg args passed as remaining
    local extra_deg_args="$@"

    RANDOM_PORT=$((8000 + RANDOM % 1000))
    python main.py \
        --config-name=$CONFIG diffusion=ddpm classifier=none \
        algo=ndtm algo.denoise=False algo.M=$M algo.sigma_y=0.005 \
        algo.u_lr=0.01 algo.u_lr_scheduler=linear algo.eta=$eta \
        algo.w_terminal=1.0 algo.w_score=$w_score algo.w_control=$w_control \
        algo.loss_type=$loss_type \
        algo.init_xT=guided algo.init_control=zero \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=$gamma \
        deg=$deg $extra_deg_args \
        loader=$LOADER loader.batch_size=$BATCH loader.num_workers=$WORKERS \
        dist.num_processes_per_node=$NGPU dist.port=$RANDOM_PORT \
        exp.t_start=0 exp.t_end=$t_end exp.num_steps=$steps \
        exp.seed=0 exp.stride=ddpm_uniform \
        exp.root=$exp_root exp.name=samples exp.ckpt_root=$CKPT_ROOT \
        exp.samples_root=$samples_root exp.overwrite=True \
        exp.use_wandb=False exp.save_ori=True exp.save_deg=True \
        exp.smoke_test=$SMOKE
}

run_dps() {
    local exp_root=$1 samples_root=$2 deg=$3 eta=$4 t_end=$5 steps=$6
    local grad_weight=${7:-1.0}
    shift 7 2>/dev/null || true
    local extra_deg_args="$@"

    RANDOM_PORT=$((8000 + RANDOM % 1000))
    python main.py \
        --config-name=$CONFIG diffusion=ddpm classifier=none \
        algo=dps algo.eta=$eta algo.sigma_y=0.005 \
        algo.grad_term_weight=$grad_weight \
        deg=$deg $extra_deg_args \
        loader=$LOADER loader.batch_size=$BATCH loader.num_workers=$WORKERS \
        dist.num_processes_per_node=$NGPU dist.port=$RANDOM_PORT \
        exp.t_start=0 exp.t_end=$t_end exp.num_steps=$steps \
        exp.seed=0 exp.stride=ddpm_uniform \
        exp.root=$exp_root exp.name=samples exp.ckpt_root=$CKPT_ROOT \
        exp.samples_root=$samples_root exp.overwrite=True \
        exp.use_wandb=False exp.save_ori=True exp.save_deg=True \
        exp.smoke_test=$SMOKE
}

EXP_BASE=$DATA_ROOT/exps/ffhq

echo "===== 5A: Fair comparison - Random inpainting ====="

echo "--- NDTM ---"
run_ndtm $EXP_BASE/fair/rand_inp \
    "ndtm_eta0.2_M2_gamma4_steps50" \
    in2_random 0.2 500 50 2 4.0 zero zero proxy \
    deg.mask_prob=0.9 deg.mask_count=1000

echo "--- DPS ---"
run_dps $EXP_BASE/fair/rand_inp \
    "dps_eta0.2_steps50" \
    in2_random 0.2 500 50 1.0 \
    deg.mask_prob=0.9 deg.mask_count=1000

echo ""
echo "===== 5A: Fair comparison - Gaussian deblurring ====="

echo "--- NDTM ---"
run_ndtm $EXP_BASE/fair/deblur_gauss \
    "ndtm_eta0.5_M2_gamma4_steps50" \
    deblur_gauss 0.5 500 50 2 4.0 zero zero proxy

echo "--- DPS ---"
run_dps $EXP_BASE/fair/deblur_gauss \
    "dps_eta0.5_steps50" \
    deblur_gauss 0.5 500 50 1.0

echo ""
echo "===== 5B: Square inpainting ====="

for sq in 128 64; do
    echo "--- NDTM square=${sq} ---"
    run_ndtm $EXP_BASE/fair/square_inp \
        "ndtm_square${sq}_eta0.2_M2_gamma4" \
        in2_square_${sq} 0.2 500 50 2 4.0 zero zero proxy \
        deg.mask_count=1000

    echo "--- DPS square=${sq} ---"
    run_dps $EXP_BASE/fair/square_inp \
        "dps_square${sq}_eta0.2" \
        in2_square_${sq} 0.2 500 50 1.0 \
        deg.mask_count=1000
done

echo ""
echo "===== 5C: Corrected formula - Random inpainting ====="

echo "--- Paper weights (ddim) ---"
run_ndtm $EXP_BASE/corrected/rand_inp \
    "ndtm_paper_ddim_weights" \
    in2_random 0.2 500 50 2 4.0 ddim ddim proxy \
    deg.mask_prob=0.9 deg.mask_count=1000

echo "--- Corrected weights (ddim/sigma^2) ---"
run_ndtm $EXP_BASE/corrected/rand_inp \
    "ndtm_corrected_ddim_weights" \
    in2_random 0.2 500 50 2 4.0 ddim_corrected ddim_corrected proxy \
    deg.mask_prob=0.9 deg.mask_count=1000

echo "--- No regularization (paper default for FFHQ) ---"
run_ndtm $EXP_BASE/corrected/rand_inp \
    "ndtm_no_reg" \
    in2_random 0.2 500 50 2 4.0 zero zero proxy \
    deg.mask_prob=0.9 deg.mask_count=1000

echo "--- Direct KL loss ---"
run_ndtm $EXP_BASE/corrected/rand_inp \
    "ndtm_direct_kl" \
    in2_random 0.2 500 50 2 4.0 zero zero direct \
    deg.mask_prob=0.9 deg.mask_count=1000

echo ""
echo "===== 5C: Corrected formula - Gaussian deblurring ====="

echo "--- Paper weights (ddim) ---"
run_ndtm $EXP_BASE/corrected/deblur_gauss \
    "ndtm_paper_ddim_weights" \
    deblur_gauss 0.5 500 50 2 4.0 ddim ddim proxy

echo "--- Corrected weights (ddim/sigma^2) ---"
run_ndtm $EXP_BASE/corrected/deblur_gauss \
    "ndtm_corrected_ddim_weights" \
    deblur_gauss 0.5 500 50 2 4.0 ddim_corrected ddim_corrected proxy

echo "--- No regularization ---"
run_ndtm $EXP_BASE/corrected/deblur_gauss \
    "ndtm_no_reg" \
    deblur_gauss 0.5 500 50 2 4.0 zero zero proxy

echo "--- Direct KL loss ---"
run_ndtm $EXP_BASE/corrected/deblur_gauss \
    "ndtm_direct_kl" \
    deblur_gauss 0.5 500 50 2 4.0 zero zero direct

echo ""
echo "===== ALL DONE ====="
echo "Finished at $(date)"
