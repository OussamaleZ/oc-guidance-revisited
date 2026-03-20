#!/bin/bash
# ImageNet 50-sample audit: paper DDIM vs no-reg on all tasks
# Usage: CUDA_VISIBLE_DEVICES=2 bash scripts/run_imagenet_audit.sh [SMOKE_TEST] [BATCH_SIZE]

set -e

SMOKE=${1:-5}
BS=${2:-10}
ROOT_DIR=$(pwd)
CKPT_ROOT=${ROOT_DIR}/ckpts
export DATA_ROOT=${ROOT_DIR}/data
EXP_BASE=${DATA_ROOT}/exps/imagenet/audit

echo "============================================="
echo "IMAGENET AUDIT: SMOKE=${SMOKE} BS=${BS}"
echo "Start: $(date)"
echo "============================================="

run_ndtm() {
    local task=$1 deg=$2 extra_deg=$3 eta=$4 M=$5 gamma=$6 w_term=$7 w_score=$8 w_control=$9
    local init_xT=${10} init_ctrl=${11} t_end=${12} steps=${13} label=${14}
    local samples_root="${task}/${label}"

    echo "[$(date +%H:%M:%S)] NDTM: ${samples_root}"
    python main.py \
        --config-name=imagenet256_uncond \
        diffusion=ddpm classifier=none algo=ndtm \
        algo.denoise=False algo.M=$M algo.sigma_y=0.005 \
        algo.u_lr=0.01 algo.u_lr_scheduler=linear \
        algo.eta=$eta algo.w_terminal=$w_term \
        algo.w_score=$w_score algo.w_control=$w_control \
        algo.init_xT=$init_xT algo.init_control=$init_ctrl \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=$gamma \
        algo.log_jvp=False \
        deg=$deg $extra_deg \
        loader=imagenet256_ddrm loader.batch_size=$BS \
        loader.num_workers=2 \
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
        --config-name=imagenet256_uncond \
        diffusion=ddpm classifier=none algo=dps \
        algo.eta=$eta algo.sigma_y=0.005 \
        algo.grad_term_weight=$grad_w algo.original=True \
        deg=$deg $extra_deg \
        loader=imagenet256_ddrm loader.batch_size=$BS \
        loader.num_workers=2 \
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

echo ""
echo "============================================="
echo "PART 1: PAPER DDIM vs NO-REG (3 tasks)"
echo "============================================="

# --- Super-res x4 ---
# Paper ImageNet: gamma=2, M=2, eta=0.1, t_end=600, w_term=50, DDIM weights
echo "--- Super-res x4 ---"
run_ndtm superres superres "deg.factor=4" 0.1 2 2.0 50.0 ddim ddim guided zero 600 50 "ndtm_paper_ddim"
run_ndtm superres superres "deg.factor=4" 0.1 2 2.0 50.0 zero zero guided zero 600 50 "ndtm_no_reg"

# --- Random inpainting ---
# Paper ImageNet: gamma=4, M=2, eta=0.0, t_end=600, w_term=50, DDIM weights
echo "--- Random inpainting ---"
run_ndtm rand_inp in2_random "" 0.0 2 4.0 50.0 ddim ddim guided zero 600 50 "ndtm_paper_ddim"
run_ndtm rand_inp in2_random "" 0.0 2 4.0 50.0 zero zero guided zero 600 50 "ndtm_no_reg"

# --- Non-linear deblur ---
# Paper ImageNet: gamma=4, M=2, eta=0.1, t_end=600, w_term=50, DDIM weights
echo "--- Non-linear deblur ---"
run_ndtm deblur non-linear_deblur "" 0.1 2 4.0 50.0 ddim ddim guided zero 600 50 "ndtm_paper_ddim"
run_ndtm deblur non-linear_deblur "" 0.1 2 4.0 50.0 zero zero guided zero 600 50 "ndtm_no_reg"

echo ""
echo "============================================="
echo "PART 2: CORRECTED FORMULA (3 tasks)"
echo "============================================="

echo "--- Super-res x4 ---"
run_ndtm superres superres "deg.factor=4" 0.1 2 2.0 50.0 ddim_corrected ddim_corrected guided zero 600 50 "ndtm_corrected_ddim"

echo "--- Random inpainting ---"
run_ndtm rand_inp in2_random "" 0.0 2 4.0 50.0 ddim_corrected ddim_corrected guided zero 600 50 "ndtm_corrected_ddim"

echo "--- Non-linear deblur ---"
run_ndtm deblur non-linear_deblur "" 0.1 2 4.0 50.0 ddim_corrected ddim_corrected guided zero 600 50 "ndtm_corrected_ddim"

echo ""
echo "============================================="
echo "PART 3: DPS COMPARISON (3 tasks)"
echo "============================================="

echo "--- Super-res x4 ---"
run_dps superres superres "deg.factor=4" 0.0 1.0 50 1000 "dps_w1"
run_dps superres superres "deg.factor=4" 0.5 1.0 1000 1000 "dps_w1_1000steps"

echo "--- Random inpainting ---"
run_dps rand_inp in2_random "" 0.0 1.0 50 600 "dps_w1"

echo "--- Non-linear deblur ---"
run_dps deblur non-linear_deblur "" 0.0 1.0 50 600 "dps_w1"

echo ""
echo "============================================="
echo "DONE. All ImageNet experiments complete."
echo "End: $(date)"
echo "============================================="

echo ""
echo "============================================="
echo "RESULTS SUMMARY"
echo "============================================="
find $EXP_BASE -name results.csv -exec sh -c 'echo "$(dirname {} | sed "s|.*audit/||"): $(tail -1 {})"' \; | sort
