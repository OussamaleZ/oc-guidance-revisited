#!/bin/bash
# 1000-image runs for publication quality
# Only runs the most important experiments (confirmed interesting from 50-sample runs)
# Usage: CUDA_VISIBLE_DEVICES=1 bash scripts/run_1000img_audit.sh

set -e

SMOKE=100  # 100 batches of 10 = 1000 images
BS=10
ROOT_DIR=$(pwd)
CKPT_ROOT=${ROOT_DIR}/ckpts
export DATA_ROOT=${ROOT_DIR}/data
EXP_BASE=${DATA_ROOT}/exps/ffhq/audit_1k

echo "============================================="
echo "NDTM AUDIT 1K IMAGES: Start $(date)"
echo "============================================="

run_ndtm() {
    local task=$1 deg=$2 extra_deg=$3 eta=$4 M=$5 gamma=$6 w_term=$7 w_score=$8 w_control=$9
    local init_xT=${10} init_ctrl=${11} t_end=${12} steps=${13} label=${14}
    local samples_root="${task}/${label}"

    echo "[$(date +%H:%M:%S)] NDTM: ${samples_root}"
    python main.py \
        --config-name=ffhq256_uncond \
        diffusion=ddpm classifier=none algo=ndtm \
        algo.denoise=False algo.M=$M algo.sigma_y=0.0 \
        algo.u_lr=0.01 algo.u_lr_scheduler=linear \
        algo.eta=$eta algo.w_terminal=$w_term \
        algo.w_score=$w_score algo.w_control=$w_control \
        algo.init_xT=$init_xT algo.init_control=$init_ctrl \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=$gamma \
        algo.log_jvp=False \
        deg=$deg $extra_deg \
        loader=imagenet256_ddrm loader.batch_size=$BS \
        dist.num_processes_per_node=1 \
        exp.num_steps=$steps exp.seed=0 exp.stride=ddpm_uniform \
        exp.t_end=$t_end \
        exp.root=$EXP_BASE exp.name=samples \
        exp.ckpt_root=$CKPT_ROOT \
        exp.samples_root="$samples_root" \
        exp.overwrite=True exp.use_wandb=False \
        exp.save_ori=True exp.save_deg=True \
        exp.smoke_test=$SMOKE 2>&1 | grep -E "PSNR|ERROR" || true
}

run_dps() {
    local task=$1 deg=$2 extra_deg=$3 eta=$4 grad_w=$5 steps=$6 t_end=$7 label=$8
    local samples_root="${task}/${label}"

    echo "[$(date +%H:%M:%S)] DPS: ${samples_root}"
    python main.py \
        --config-name=ffhq256_uncond \
        diffusion=ddpm classifier=none algo=dps \
        algo.eta=$eta algo.sigma_y=0.0 \
        algo.grad_term_weight=$grad_w algo.original=True \
        deg=$deg $extra_deg \
        loader=imagenet256_ddrm loader.batch_size=$BS \
        dist.num_processes_per_node=1 \
        exp.num_steps=$steps exp.seed=0 exp.stride=ddpm_uniform \
        exp.t_end=$t_end \
        exp.root=$EXP_BASE exp.name=samples \
        exp.ckpt_root=$CKPT_ROOT \
        exp.samples_root="$samples_root" \
        exp.overwrite=True exp.use_wandb=False \
        exp.save_ori=True exp.save_deg=True \
        exp.smoke_test=$SMOKE 2>&1 | grep -E "PSNR|ERROR" || true
}

echo "=== CORRECTED FORMULA (3 tasks) ==="

# Super-res: paper DDIM, no reg, corrected DDIM
run_ndtm superres superres "deg.factor=4" 0.7 5 1.0 50.0 ddim ddim guided zero 400 50 "ndtm_paper_ddim"
run_ndtm superres superres "deg.factor=4" 0.7 5 1.0 50.0 zero zero guided zero 400 50 "ndtm_no_reg"
run_ndtm superres superres "deg.factor=4" 0.7 5 1.0 50.0 ddim_corrected ddim_corrected guided zero 400 50 "ndtm_corrected_ddim"

# Random inpainting
run_ndtm rand_inp in2_random "" 0.2 2 4.0 1.0 zero zero guided zero 500 50 "ndtm_no_reg"
run_ndtm rand_inp in2_random "" 0.2 2 4.0 1.0 ddim ddim guided zero 500 50 "ndtm_paper_ddim"
run_ndtm rand_inp in2_random "" 0.2 2 4.0 1.0 ddim_corrected ddim_corrected guided zero 500 50 "ndtm_corrected_ddim"

# Gaussian deblur
run_ndtm deblur_gauss deblur_gauss "" 0.5 2 4.0 1.0 zero zero guided zero 500 50 "ndtm_no_reg"
run_ndtm deblur_gauss deblur_gauss "" 0.5 2 4.0 1.0 ddim ddim guided zero 500 50 "ndtm_paper_ddim"
run_ndtm deblur_gauss deblur_gauss "" 0.5 2 4.0 1.0 ddim_corrected ddim_corrected guided zero 500 50 "ndtm_corrected_ddim"

echo "=== FAIR COMPARISON NDTM vs DPS (3 tasks) ==="

# Super-res
run_ndtm superres superres "deg.factor=4" 0.0 5 1.0 1.0 zero zero random zero 1000 50 "ndtm_M5_eta0"
run_dps  superres superres "deg.factor=4" 0.0 1.0 50 1000 "dps_w1_eta0"

# Random inpainting
run_ndtm rand_inp in2_random "" 0.2 2 4.0 1.0 zero zero guided zero 500 50 "ndtm_M2_eta02"
run_dps  rand_inp in2_random "" 0.2 1.0 50 500 "dps_w1_eta02"

# Gaussian deblur
run_ndtm deblur_gauss deblur_gauss "" 0.5 2 4.0 1.0 zero zero guided zero 500 50 "ndtm_M2_eta05"
run_dps  deblur_gauss deblur_gauss "" 0.5 1.0 50 500 "dps_w1_eta05"

echo ""
echo "============================================="
echo "1K RUNS DONE. $(date)"
echo "============================================="

find $EXP_BASE -name results.csv -exec sh -c 'echo "$(dirname {} | sed "s|.*audit_1k/||"): $(tail -1 {})"' \; | sort
