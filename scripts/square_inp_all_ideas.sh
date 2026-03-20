#!/bin/bash
cd /mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited
source .venv/bin/activate
export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data

GPU=${1:-1}
export CUDA_VISIBLE_DEVICES=$GPU

CKPT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/ckpts
EXPROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/ffhq/square_inp_all

COMMON="--config-name=ffhq256_uncond diffusion=ddpm classifier=none algo=ndtm \
  algo.denoise=False algo.sigma_y=0.0 algo.u_lr=0.01 algo.u_lr_scheduler=linear \
  algo.w_score=zero algo.w_control=zero algo.init_xT=guided algo.init_control=zero \
  algo.log_jvp=False algo.loss_type=proxy algo.plot_u=False \
  +algo.rndc=False +algo.ensemble=False +algo.adaptive_M=False +algo.wt_schedule=constant \
  +algo.gauss_newton=False +algo.hybrid=False +algo.reuse_forward=False \
  +algo.preconditioned=False +algo.precond_lam_floor=0.01 \
  +algo.gamma_obs=null +algo.gamma_mask=null +algo.cf_init_lam=0.0 \
  loader=imagenet256_ddrm loader.batch_size=2 loader.num_workers=2 \
  dist.num_processes_per_node=1 exp.t_start=0 exp.t_end=600 exp.num_steps=50 \
  exp.seed=0 exp.stride=ddpm_uniform exp.name=samples \
  exp.root=$EXPROOT exp.ckpt_root=$CKPT exp.overwrite=True exp.use_wandb=False \
  exp.save_ori=True exp.save_deg=True exp.smoke_test=1 \
  algo.w_terminal=50.0 algo.M=5 algo.eta=0.0 \
  algo.combine_fn.name=additive algo.combine_fn.gamma_t=1.0 \
  deg=in2_square_128"

PORT=${2:-8600}
run_exp() {
  local name=$1
  shift
  PORT=$((PORT + 1))
  echo "===== $name ====="
  echo "  Started: $(date)"
  python main.py $COMMON "$@" exp.samples_root="$name" dist.port=$PORT 2>&1 | grep -E "PSNR|LPIPS|SSIM|Error|Traceback" | tail -5
  echo "  Finished: $(date)"
  echo ""
}

# Part determined by $3: "A" = first half, "B" = second half
PART=${3:-ALL}

if [ "$PART" = "A" ] || [ "$PART" = "ALL" ]; then
echo "=== PART A ==="

# Baseline
run_exp "baseline"

# Eta variations
run_exp "eta_0.3" algo.eta=0.3
run_exp "eta_0.5" algo.eta=0.5
run_exp "eta_0.7" algo.eta=0.7
run_exp "eta_1.0" algo.eta=1.0

# No-reg is already the baseline (w_score=zero, w_control=zero)

# Round 1 ideas
# Annealed w_T
run_exp "anneal_wt" +algo.wt_schedule=linear

# Gauss-Newton
run_exp "gauss_newton" +algo.gauss_newton=True

# Hybrid GN (high noise GN, low noise backprop)
run_exp "hybrid_gn" +algo.hybrid=True

# M=1 (faster)
run_exp "M1" algo.M=1

# M=10 (more inner steps)
run_exp "M10" algo.M=10

fi

if [ "$PART" = "B" ] || [ "$PART" = "ALL" ]; then
echo "=== PART B ==="

# Round 1.5 ideas
# Closed-form init + M=5
run_exp "cf_init" algo.init_control=closedform

# Preconditioned GD
run_exp "precond" +algo.preconditioned=True

# Per-pixel gamma (obs=1.0, mask=0.5)
run_exp "gamma_obs1_mask05" +algo.gamma_obs=1.0 +algo.gamma_mask=0.5
run_exp "gamma_obs1_mask02" +algo.gamma_obs=1.0 +algo.gamma_mask=0.2

# Round 2 ideas
# Gradient normalization
run_exp "gradnorm_unit" +algo.grad_norm_mode=unit
run_exp "gradnorm_residual" +algo.grad_norm_mode=residual
run_exp "gradnorm_clip1" +algo.grad_norm_mode=clip +algo.grad_clip_val=1.0

# DiffStateGrad
run_exp "dsg99" +algo.diffstategrad=True +algo.dsg_var_cutoff=0.99
run_exp "dsg95" +algo.diffstategrad=True +algo.dsg_var_cutoff=0.95

# Multi-scale
run_exp "ms64" +algo.multiscale=True +algo.multiscale_res=64

# Resampling
run_exp "resample10" +algo.resample=resample +algo.resample_interval=10

# Combos: eta + resampling, eta + dsg
run_exp "eta07_resample" algo.eta=0.7 +algo.resample=resample +algo.resample_interval=10
run_exp "eta07_dsg99" algo.eta=0.7 +algo.diffstategrad=True +algo.dsg_var_cutoff=0.99

fi

echo "=== ALL DONE ==="
