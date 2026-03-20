#!/bin/bash
# Direction C: Full eta sweep across all tasks
# 4 tasks × 11 eta values = 44 experiments, 50 images each

SMOKE=${1:-5}   # 5 = 50 images
BS=${2:-10}
GPU=${3:-3}

export CUDA_VISIBLE_DEVICES=$GPU
export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data
CKPT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/ckpts
EXP=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/ffhq/eta_sweep

COMMON="--config-name=ffhq256_uncond diffusion=ddpm classifier=none algo=ndtm \
    algo.denoise=False algo.sigma_y=0.0 algo.u_lr=0.01 algo.u_lr_scheduler=linear \
    algo.w_score=zero algo.w_control=zero algo.init_xT=guided algo.init_control=zero \
    algo.log_jvp=False algo.loss_type=proxy algo.plot_u=False \
    +algo.rndc=False +algo.ensemble=False +algo.adaptive_M=False +algo.wt_schedule=constant \
    +algo.gauss_newton=False +algo.hybrid=False +algo.reuse_forward=False \
    +algo.preconditioned=False +algo.precond_lam_floor=0.01 \
    +algo.gamma_obs=null +algo.gamma_mask=null +algo.cf_init_lam=0.0 \
    loader=imagenet256_ddrm loader.batch_size=$BS loader.num_workers=2 \
    dist.num_processes_per_node=1 \
    exp.t_start=0 exp.t_end=600 exp.num_steps=50 exp.seed=0 \
    exp.stride=ddpm_uniform exp.name=samples \
    exp.root=$EXP exp.ckpt_root=$CKPT \
    exp.overwrite=True exp.use_wandb=False exp.save_ori=True exp.save_deg=True exp.smoke_test=$SMOKE"

PORT=8000

echo "Using GPU: $GPU"
echo "============================================="
echo "ETA SWEEP: SMOKE=$SMOKE BS=$BS GPU=$GPU"
echo "Start: $(date)"
echo "============================================="

run_exp() {
    local name=$1
    shift
    echo ""
    echo "=== [$name] Started: $(date) ==="
    python main.py $COMMON "$@" dist.port=$PORT exp.samples_root=$name 2>&1 | grep -E "PSNR|ERROR"
    echo "=== [$name] Finished: $(date) ==="
    PORT=$((PORT + 1))
}

# Task 1: Super-resolution x4 (M=5, gamma=1.0)
echo ""
echo "=== TASK: Super-resolution x4 ==="
for eta in 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0; do
    run_exp "sr_eta_${eta}" \
        algo.w_terminal=50.0 algo.M=5 algo.eta=$eta \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=1.0 \
        deg=superres deg.factor=4
done

# Task 2: Random inpainting 90% (M=2, gamma=4.0)
echo ""
echo "=== TASK: Random inpainting 90% ==="
for eta in 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0; do
    run_exp "inp_eta_${eta}" \
        algo.w_terminal=1.0 algo.M=2 algo.eta=$eta \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=4.0 \
        deg=in2_random deg.mask_prob=0.9 deg.mask_count=1000
done

# Task 3: Gaussian deblur (M=2, gamma=4.0)
echo ""
echo "=== TASK: Gaussian deblur ==="
for eta in 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0; do
    run_exp "deblur_eta_${eta}" \
        algo.w_terminal=1.0 algo.M=2 algo.eta=$eta \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=4.0 \
        deg=deblur_gauss deg.sigma=10
done

# Task 4: Square inpainting 128x128 (M=2, gamma=4.0)
echo ""
echo "=== TASK: Square inpainting 128x128 ==="
for eta in 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0; do
    run_exp "square_inp_eta_${eta}" \
        algo.w_terminal=1.0 algo.M=2 algo.eta=$eta \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=4.0 \
        deg=in2_square_128
done

echo ""
echo "============================================="
echo "ALL DONE: $(date)"
echo "============================================="
echo ""
echo "=== RESULTS SUMMARY ==="
find $EXP -name results.csv -exec sh -c 'echo "$(dirname {} | sed "s|.*eta_sweep/||"): $(tail -1 {})"' \; | sort
