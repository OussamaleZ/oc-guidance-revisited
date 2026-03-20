#!/bin/bash
# ImageNet regularization audit: paper settings vs no-reg
# Tests 3 tasks x 2 reg settings = 6 experiments (50 samples each)
# Skips super-res (already done), reruns inpainting + deblur with log_jvp=False

set -e

export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data

SMOKE=${1:-5}
BS=${2:-10}
EXP_ROOT=${DATA_ROOT}/exps/imagenet/audit
CKPT_ROOT=${DATA_ROOT}/ckpts

echo "Starting ImageNet reg audit v2 (SMOKE=${SMOKE}, BS=${BS})"
echo "Date: $(date)"

run_experiment() {
    local name=$1
    local deg=$2
    local w_control=$3
    local w_score=$4
    local gamma=$5
    local eta=$6
    local extra_args=$7

    echo ""
    echo "============================================================"
    echo "  ${name} | deg=${deg} | w_control=${w_control} | gamma=${gamma} eta=${eta}"
    echo "  Started: $(date)"
    echo "============================================================"

    RANDOM_PORT=$((8000 + RANDOM % 1000))

    python main.py \
        --config-name=imagenet256_uncond \
        diffusion=ddpm \
        classifier=none \
        algo=ndtm \
        algo.denoise=False \
        algo.M=2 \
        algo.sigma_y=0.005 \
        algo.u_lr=0.01 \
        algo.u_lr_scheduler=linear \
        algo.eta=${eta} \
        algo.w_terminal=50.0 \
        algo.w_score=${w_score} \
        algo.w_control=${w_control} \
        algo.init_xT=guided \
        algo.init_control=zero \
        algo.combine_fn.name=additive \
        algo.combine_fn.gamma_t=${gamma} \
        algo.log_jvp=False \
        deg=${deg} \
        ${extra_args} \
        loader=imagenet256_ddrm \
        loader.batch_size=${BS} \
        loader.num_workers=2 \
        dist.num_processes_per_node=1 \
        dist.port=${RANDOM_PORT} \
        exp.t_start=0 \
        exp.t_end=600 \
        exp.num_steps=50 \
        exp.seed=0 \
        exp.stride=ddpm_uniform \
        exp.root=${EXP_ROOT} \
        exp.name=samples \
        exp.ckpt_root=${CKPT_ROOT} \
        exp.samples_root=${name} \
        exp.overwrite=True \
        exp.use_wandb=False \
        exp.save_ori=True \
        exp.save_deg=True \
        exp.smoke_test=${SMOKE} || echo "FAILED: ${name}"

    echo "  Finished: $(date)"
}

# Random inpainting: paper uses ddim reg on ImageNet
run_experiment "audit_inp_paper" "in2_random" "ddim" "ddim" "4.0" "0.0" "deg.mask_prob=0.9 deg.mask_count=1000"
run_experiment "audit_inp_noreg" "in2_random" "zero" "zero" "4.0" "0.0" "deg.mask_prob=0.9 deg.mask_count=1000"

# Non-linear deblur: paper uses ddim reg; must use random init (no SVD for non-linear op)
run_experiment "audit_deblur_paper" "non-linear_deblur" "ddim" "ddim" "4.0" "0.1" "algo.init_xT=random"
run_experiment "audit_deblur_noreg" "non-linear_deblur" "zero" "zero" "4.0" "0.1" "algo.init_xT=random"

echo ""
echo "============================================================"
echo "All experiments complete! $(date)"
echo "============================================================"

# Print results
echo ""
echo "RESULTS:"
for d in ${EXP_ROOT}/audit_*/; do
    if [ -f "${d}/results.csv" ]; then
        echo "$(basename $d): $(tail -1 ${d}/results.csv)"
    fi
done
