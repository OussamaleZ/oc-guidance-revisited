#!/bin/bash
cd /mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited
source .venv/bin/activate
export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data

GPU=${1:-1}
export CUDA_VISIBLE_DEVICES=$GPU

CKPT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/ckpts
EXPROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/ffhq/avg_test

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
  deg=in2_square_128 +algo.avg=True"

PORT=8700
run_exp() {
  local name=$1
  shift
  PORT=$((PORT + 1))
  echo "===== $name ====="
  python main.py $COMMON "$@" exp.samples_root="$name" dist.port=$PORT 2>&1 | grep -E "PSNR|LPIPS" | tail -1
  echo ""
}

echo "=== AVG SWEEP: beta and lambda ==="

# Range-only baseline
run_exp "range_only_lam001" +algo.avg_beta=0.0 +algo.avg_lambda=0.01
run_exp "range_only_lam0" +algo.avg_beta=0.0 +algo.avg_lambda=0.0
run_exp "range_only_lam1" +algo.avg_beta=0.0 +algo.avg_lambda=1.0

# Beta sweep with lam=0.01
run_exp "b0.01_lam001" +algo.avg_beta=0.01 +algo.avg_lambda=0.01
run_exp "b0.05_lam001" +algo.avg_beta=0.05 +algo.avg_lambda=0.01
run_exp "b0.1_lam001" +algo.avg_beta=0.1 +algo.avg_lambda=0.01
run_exp "b0.5_lam001" +algo.avg_beta=0.5 +algo.avg_lambda=0.01
run_exp "b1.0_lam001" +algo.avg_beta=1.0 +algo.avg_lambda=0.01
run_exp "b2.0_lam001" +algo.avg_beta=2.0 +algo.avg_lambda=0.01
run_exp "b5.0_lam001" +algo.avg_beta=5.0 +algo.avg_lambda=0.01

# Best beta with different lambda
run_exp "b0.1_lam0" +algo.avg_beta=0.1 +algo.avg_lambda=0.0
run_exp "b0.1_lam1" +algo.avg_beta=0.1 +algo.avg_lambda=1.0

# Try with eta=0.7 (helped before)
run_exp "b0.1_lam001_eta07" +algo.avg_beta=0.1 +algo.avg_lambda=0.01 algo.eta=0.7
run_exp "b0.5_lam001_eta07" +algo.avg_beta=0.5 +algo.avg_lambda=0.01 algo.eta=0.7
run_exp "b1.0_lam001_eta07" +algo.avg_beta=1.0 +algo.avg_lambda=0.01 algo.eta=0.7

# Try with autograd JVP instead of finite diff
run_exp "b0.1_autograd" +algo.avg_beta=0.1 +algo.avg_lambda=0.01 +algo.avg_jvp_mode=autograd

echo "=== DONE ==="
