#!/bin/bash
# ImageNet 50-sample audit: DDIM-regularized (paper) vs no-reg NDTM
# 3 tasks x 2 settings = 6 experiments
# 50 samples = 5 batches of 10

set -e

export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data
WORK_DIR=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited
cd "$WORK_DIR"
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=2

exp_root=${DATA_ROOT}/exps/imagenet/audit
ckpt_root=${DATA_ROOT}/ckpts
save_deg=True
save_ori=True
smoke_test=5       # 5 batches
batch_size=10      # x 10 = 50 samples

## Dataset and Model Params ##
config_name=imagenet256_uncond
loader=imagenet256_ddrm

## Common NDTM params ##
algo=ndtm
w_terminal=50.0
algo_init_xT=guided
algo_init_control=zero
combine_fn_name=additive
u_lr=0.01
u_lr_scheduler=linear
sigma_y=0.005
diffusion_steps=50
M=2
t_start=0
t_end=600

run_experiment() {
    local task_name=$1
    local deg_file=$2
    local gamma=$3
    local eta=$4
    local w_control=$5
    local w_score=$6
    local reg_label=$7
    shift 7
    # remaining args are task-specific overrides

    local samples_root="audit_${task_name}_${reg_label}"

    RANDOM_PORT=$((8000 + RANDOM % 1000))
    echo ""
    echo "============================================================"
    echo "  Task: ${task_name} | Reg: ${reg_label} | gamma=${gamma} eta=${eta} w_control=${w_control} w_score=${w_score}"
    echo "  Started: $(date)"
    echo "============================================================"

    python main.py \
        --config-name=$config_name \
        diffusion=ddpm \
        classifier=none \
        algo=$algo \
        algo.denoise=False \
        algo.M=$M \
        algo.sigma_y=$sigma_y \
        algo.u_lr=$u_lr \
        algo.u_lr_scheduler=$u_lr_scheduler \
        algo.eta=$eta \
        algo.w_terminal=$w_terminal \
        algo.w_score=$w_score \
        algo.w_control=$w_control \
        algo.init_xT=${algo_init_xT} \
        algo.init_control=${algo_init_control} \
        algo.combine_fn.name=${combine_fn_name} \
        algo.combine_fn.gamma_t=${gamma} \
        deg=${deg_file} \
        "$@" \
        loader=$loader \
        loader.batch_size=$batch_size \
        loader.num_workers=2 \
        dist.num_processes_per_node=1 \
        dist.port=$RANDOM_PORT \
        exp.t_start=$t_start \
        exp.t_end=$t_end \
        exp.num_steps=${diffusion_steps} \
        exp.seed=0 \
        exp.stride=ddpm_uniform \
        exp.root=$exp_root \
        exp.name=samples \
        exp.ckpt_root=$ckpt_root \
        exp.samples_root=$samples_root \
        exp.overwrite=True \
        exp.use_wandb=False \
        exp.save_ori=$save_ori \
        exp.save_deg=$save_deg \
        exp.smoke_test=$smoke_test

    echo "  Finished: $(date)"
}

echo "Starting ImageNet regularization audit (50 samples)"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Date: $(date)"
echo ""

# =============================================
# 1. Super-resolution (paper: gamma=2.0, eta=0.1)
# =============================================
# Paper setting (ddim/ddim)
run_experiment "superres" "superres" 2.0 0.1 ddim ddim "paper" \
    deg.factor=4

# No-reg (zero/zero)
run_experiment "superres" "superres" 2.0 0.1 zero zero "noreg" \
    deg.factor=4

# =============================================
# 2. Random inpainting (paper: gamma=4.0, eta=0.0)
# =============================================
# Paper setting (ddim/ddim)
run_experiment "random_inp" "in2_random" 4.0 0.0 ddim ddim "paper" \
    deg.mask_prob=0.9 deg.mask_count=1000

# No-reg (zero/zero)
run_experiment "random_inp" "in2_random" 4.0 0.0 zero zero "noreg" \
    deg.mask_prob=0.9 deg.mask_count=1000

# =============================================
# 3. Non-linear deblur (paper: gamma=4.0, eta=0.1)
# =============================================
# Paper setting (ddim/ddim)
run_experiment "nonlinear_deblur" "non-linear_deblur" 4.0 0.1 ddim ddim "paper"

# No-reg (zero/zero)
run_experiment "nonlinear_deblur" "non-linear_deblur" 4.0 0.1 zero zero "noreg"

echo ""
echo "============================================================"
echo "All 6 experiments complete! $(date)"
echo "Results in: ${exp_root}"
echo "============================================================"
