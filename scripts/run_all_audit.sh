#!/bin/bash
# Master experiment script for NDTM audit
# Runs all combinations: tasks x algorithms x settings
# Usage: CUDA_VISIBLE_DEVICES=1 bash scripts/run_all_audit.sh [SMOKE_TEST] [BATCH_SIZE]
#   SMOKE_TEST: number of batches (default: 5 for 50 images with batch=10)
#   BATCH_SIZE: batch size (default: 10)

set -e

SMOKE=${1:-5}
BS=${2:-10}
ROOT_DIR=$(pwd)
CKPT_ROOT=${ROOT_DIR}/ckpts
export DATA_ROOT=${ROOT_DIR}/data
EXP_BASE=${DATA_ROOT}/exps/ffhq/audit

echo "============================================="
echo "NDTM AUDIT: SMOKE=${SMOKE} BS=${BS}"
echo "Start: $(date)"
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

echo ""
echo "============================================="
echo "PART 1: CORRECTED FORMULA COMPARISON (3 tasks)"
echo "============================================="

# --- Super-res x4 ---
# Paper's best: guided init, eta=0.7, t_end=400, w_term=50, DDIM weights, gamma=1
echo "--- Super-res x4 ---"
run_ndtm superres superres "deg.factor=4" 0.7 5 1.0 50.0 ddim ddim guided zero 400 50 "ndtm_paper_ddim"
run_ndtm superres superres "deg.factor=4" 0.7 5 1.0 50.0 zero zero guided zero 400 50 "ndtm_no_reg"
run_ndtm superres superres "deg.factor=4" 0.0 5 1.0 1.0 zero zero random zero 1000 50 "ndtm_no_reg_eta0"
run_ndtm superres superres "deg.factor=4" 0.7 5 1.0 50.0 ddim_corrected ddim_corrected guided zero 400 50 "ndtm_corrected_ddim"

# --- Random inpainting ---
echo "--- Random inpainting ---"
run_ndtm rand_inp in2_random "" 0.2 2 4.0 1.0 zero zero guided zero 500 50 "ndtm_no_reg"
run_ndtm rand_inp in2_random "" 0.2 2 4.0 1.0 ddim ddim guided zero 500 50 "ndtm_paper_ddim"
run_ndtm rand_inp in2_random "" 0.2 2 4.0 1.0 ddim_corrected ddim_corrected guided zero 500 50 "ndtm_corrected_ddim"

# --- Gaussian deblur ---
echo "--- Gaussian deblur ---"
run_ndtm deblur_gauss deblur_gauss "" 0.5 2 4.0 1.0 zero zero guided zero 500 50 "ndtm_no_reg"
run_ndtm deblur_gauss deblur_gauss "" 0.5 2 4.0 1.0 ddim ddim guided zero 500 50 "ndtm_paper_ddim"
run_ndtm deblur_gauss deblur_gauss "" 0.5 2 4.0 1.0 ddim_corrected ddim_corrected guided zero 500 50 "ndtm_corrected_ddim"


echo ""
echo "============================================="
echo "PART 2: FAIR COMPARISON NDTM vs DPS (3 tasks)"
echo "============================================="

# Same NFE budget: NDTM with M=2 at 50 steps = 100+50 NFE; DPS at 50 steps = 50 NFE
# (NDTM always uses more NFE due to inner loop)

echo "--- Super-res x4 ---"
run_ndtm superres superres "deg.factor=4" 0.0 5 1.0 1.0 zero zero random zero 1000 50 "ndtm_M5_eta0"
run_ndtm superres superres "deg.factor=4" 0.7 5 1.0 50.0 zero zero guided zero 400 50 "ndtm_M5_paper_settings"
run_dps  superres superres "deg.factor=4" 0.0 1.0 50 1000 "dps_w1_eta0"
run_dps  superres superres "deg.factor=4" 0.0 0.1 50 1000 "dps_w01_eta0"
run_dps  superres superres "deg.factor=4" 0.5 1.0 1000 1000 "dps_w1_eta05_1000steps"

echo "--- Random inpainting ---"
run_ndtm rand_inp in2_random "" 0.2 2 4.0 1.0 zero zero guided zero 500 50 "ndtm_M2_eta02"
run_dps  rand_inp in2_random "" 0.2 1.0 50 500 "dps_w1_eta02"
run_dps  rand_inp in2_random "" 0.2 0.1 50 500 "dps_w01_eta02"

echo "--- Gaussian deblur ---"
run_ndtm deblur_gauss deblur_gauss "" 0.5 2 4.0 1.0 zero zero guided zero 500 50 "ndtm_M2_eta05"
run_dps  deblur_gauss deblur_gauss "" 0.5 1.0 50 500 "dps_w1_eta05"
run_dps  deblur_gauss deblur_gauss "" 0.5 0.1 50 500 "dps_w01_eta05"


echo ""
echo "============================================="
echo "PART 3: INITIALIZATION STRATEGIES (super-res)"
echo "============================================="

echo "--- Cold start (zero) ---"
run_ndtm superres_init superres "deg.factor=4" 0.0 5 1.0 1.0 zero zero random zero 1000 50 "cold_start"

echo "--- Warm start (causal-zero) ---"
run_ndtm superres_init superres "deg.factor=4" 0.0 5 1.0 1.0 zero zero random causal-zero 1000 50 "warm_causal_zero"

echo "--- Warm start rescaled ---"
run_ndtm superres_init superres "deg.factor=4" 0.0 5 1.0 1.0 zero zero random causal-rescaled 1000 50 "warm_causal_rescaled"

echo "--- DPS direction init ---"
run_ndtm superres_init superres "deg.factor=4" 0.0 5 1.0 1.0 zero zero random dps_direction 1000 50 "dps_direction_init"

echo "--- Also test inits on rand_inp ---"
run_ndtm rand_inp_init in2_random "" 0.2 2 4.0 1.0 zero zero guided zero 500 50 "cold_start"
run_ndtm rand_inp_init in2_random "" 0.2 2 4.0 1.0 zero zero guided causal-zero 500 50 "warm_causal_zero"
run_ndtm rand_inp_init in2_random "" 0.2 2 4.0 1.0 zero zero guided dps_direction 500 50 "dps_direction_init"


echo ""
echo "============================================="
echo "PART 4: DDPM COMPATIBILITY (eta > 0)"
echo "============================================="

echo "--- NDTM with different eta values on super-res ---"
run_ndtm superres_eta superres "deg.factor=4" 0.0 5 1.0 1.0 zero zero random zero 1000 50 "eta0"
run_ndtm superres_eta superres "deg.factor=4" 0.3 5 1.0 1.0 zero zero random zero 1000 50 "eta03"
run_ndtm superres_eta superres "deg.factor=4" 0.5 5 1.0 1.0 zero zero random zero 1000 50 "eta05"
run_ndtm superres_eta superres "deg.factor=4" 0.7 5 1.0 50.0 zero zero guided zero 400 50 "eta07_paper"
run_ndtm superres_eta superres "deg.factor=4" 1.0 5 1.0 1.0 zero zero random zero 1000 50 "eta1_ddpm"

echo "--- NDTM with DDPM weights (w_score=ddpm, w_control=ddpm) ---"
run_ndtm superres_ddpm superres "deg.factor=4" 1.0 5 1.0 1.0 ddpm ddpm random zero 1000 50 "ndtm_ddpm_weights_eta1"
run_ndtm superres_ddpm superres "deg.factor=4" 0.7 5 1.0 50.0 ddpm ddpm guided zero 400 50 "ndtm_ddpm_weights_eta07"


echo ""
echo "============================================="
echo "PART 5: M AND GAMMA SENSITIVITY (super-res, no reg)"
echo "============================================="

echo "--- M sweep ---"
run_ndtm superres_M superres "deg.factor=4" 0.0 1 1.0 1.0 zero zero random zero 1000 50 "M1"
run_ndtm superres_M superres "deg.factor=4" 0.0 2 1.0 1.0 zero zero random zero 1000 50 "M2"
run_ndtm superres_M superres "deg.factor=4" 0.0 3 1.0 1.0 zero zero random zero 1000 50 "M3"
run_ndtm superres_M superres "deg.factor=4" 0.0 5 1.0 1.0 zero zero random zero 1000 50 "M5"
run_ndtm superres_M superres "deg.factor=4" 0.0 10 1.0 1.0 zero zero random zero 1000 50 "M10"

echo "--- Gamma sweep ---"
run_ndtm superres_gamma superres "deg.factor=4" 0.0 5 0.5 1.0 zero zero random zero 1000 50 "gamma05"
run_ndtm superres_gamma superres "deg.factor=4" 0.0 5 1.0 1.0 zero zero random zero 1000 50 "gamma1"
run_ndtm superres_gamma superres "deg.factor=4" 0.0 5 2.0 1.0 zero zero random zero 1000 50 "gamma2"
run_ndtm superres_gamma superres "deg.factor=4" 0.0 5 4.0 1.0 zero zero random zero 1000 50 "gamma4"


echo ""
echo "============================================="
echo "DONE. All experiments complete."
echo "End: $(date)"
echo "============================================="

# Collect all results
echo ""
echo "============================================="
echo "RESULTS SUMMARY"
echo "============================================="
find $EXP_BASE -name results.csv -exec sh -c 'echo "$(dirname {} | sed "s|.*audit/||"): $(tail -1 {})"' \; | sort
