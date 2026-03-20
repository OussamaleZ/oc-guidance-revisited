#!/bin/bash
cd /mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited
source .venv/bin/activate
export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data

GPU=${1:-1}
export CUDA_VISIBLE_DEVICES=$GPU

CKPT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/ckpts
EXPROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/ffhq/square_inp_50img

COMMON="--config-name=ffhq256_uncond diffusion=ddpm classifier=none algo=ndtm \
  algo.denoise=False algo.sigma_y=0.0 algo.u_lr=0.01 algo.u_lr_scheduler=linear \
  algo.w_score=zero algo.w_control=zero algo.init_xT=guided algo.init_control=zero \
  algo.log_jvp=False algo.loss_type=proxy algo.plot_u=False \
  +algo.rndc=False +algo.ensemble=False +algo.adaptive_M=False +algo.wt_schedule=constant \
  +algo.gauss_newton=False +algo.hybrid=False +algo.reuse_forward=False \
  +algo.preconditioned=False +algo.precond_lam_floor=0.01 \
  +algo.gamma_obs=null +algo.gamma_mask=null +algo.cf_init_lam=0.0 \
  loader=imagenet256_ddrm loader.batch_size=10 loader.num_workers=2 \
  dist.num_processes_per_node=1 exp.t_start=0 exp.t_end=600 exp.num_steps=50 \
  exp.seed=0 exp.stride=ddpm_uniform exp.name=samples \
  exp.root=$EXPROOT exp.ckpt_root=$CKPT exp.overwrite=True exp.use_wandb=False \
  exp.save_ori=True exp.save_deg=True exp.smoke_test=5 \
  algo.w_terminal=50.0 \
  algo.combine_fn.name=additive algo.combine_fn.gamma_t=1.0"

PORT=${2:-8800}
run_exp() {
  local name=$1
  shift
  PORT=$((PORT + 1))
  echo "===== $name ====="
  echo "  Started: $(date)"
  python main.py $COMMON "$@" exp.samples_root="$name" dist.port=$PORT 2>&1 | grep -E "PSNR|LPIPS|SSIM" | tail -3
  echo "  Finished: $(date)"
  echo ""
}

PART=${3:-ALL}

if [ "$PART" = "A" ] || [ "$PART" = "ALL" ]; then
echo "=== SQUARE INPAINTING 128 — PART A (GPU $GPU) ==="

# 1. Baseline
run_exp "sq_baseline" deg=in2_square_128 algo.M=5 algo.eta=0.0

# 2. eta=0.7 + Resampling
run_exp "sq_eta07_resample" deg=in2_square_128 algo.M=5 algo.eta=0.7 +algo.resample=resample +algo.resample_interval=10

# 3. CF-init M=5
run_exp "sq_cf_init" deg=in2_square_128 algo.M=5 algo.eta=0.0 algo.init_control=closedform

# 4. CF-init + eta=0.7
run_exp "sq_cf_init_eta07" deg=in2_square_128 algo.M=5 algo.eta=0.7 algo.init_control=closedform

# Random inpainting versions
# R1. Baseline (M=2)
run_exp "ri_baseline" deg=in2_random deg.mask_prob=0.9 deg.mask_count=1000 algo.M=2 algo.eta=0.0

# R2. eta=0.7 + Resampling (M=2)
run_exp "ri_eta07_resample" deg=in2_random deg.mask_prob=0.9 deg.mask_count=1000 algo.M=2 algo.eta=0.7 +algo.resample=resample +algo.resample_interval=10

echo "=== PART A DONE ==="
fi

if [ "$PART" = "B" ] || [ "$PART" = "ALL" ]; then
echo "=== SQUARE INPAINTING 128 — PART B (GPU $GPU) ==="

# 5. CF-init + eta=0.7 + Resampling
run_exp "sq_cf_eta07_resample" deg=in2_square_128 algo.M=5 algo.eta=0.7 algo.init_control=closedform +algo.resample=resample +algo.resample_interval=10

# 6. M=10 + eta=0.7
run_exp "sq_M10_eta07" deg=in2_square_128 algo.M=10 algo.eta=0.7

# 7. eta=0.7 only
run_exp "sq_eta07" deg=in2_square_128 algo.M=5 algo.eta=0.7

# 8. Resampling only
run_exp "sq_resample" deg=in2_square_128 algo.M=5 algo.eta=0.0 +algo.resample=resample +algo.resample_interval=10

# Random inpainting versions
# R3. CF-init (M=2)
run_exp "ri_cf_init" deg=in2_random deg.mask_prob=0.9 deg.mask_count=1000 algo.M=2 algo.eta=0.0 algo.init_control=closedform

# R4. CF-init + eta=0.7 (M=2)
run_exp "ri_cf_init_eta07" deg=in2_random deg.mask_prob=0.9 deg.mask_count=1000 algo.M=2 algo.eta=0.7 algo.init_control=closedform

# R5. CF-init + eta=0.7 + Resampling (M=2)
run_exp "ri_cf_eta07_resample" deg=in2_random deg.mask_prob=0.9 deg.mask_count=1000 algo.M=2 algo.eta=0.7 algo.init_control=closedform +algo.resample=resample +algo.resample_interval=10

echo "=== PART B DONE ==="
fi
