#!/bin/bash
cd /mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited
source .venv/bin/activate
export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data

GPU=${1:-1}
export CUDA_VISIBLE_DEVICES=$GPU

CKPT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/ckpts
EXPROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/ffhq/round2_quick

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
  algo.combine_fn.name=additive algo.combine_fn.gamma_t=1.0"

PORT=8200
run_exp() {
  local name=$1
  shift
  PORT=$((PORT + 1))
  echo "===== $name ====="
  echo "  Started: $(date)"
  python main.py $COMMON "$@" exp.samples_root="$name" dist.port=$PORT 2>&1 | grep -E "PSNR|LPIPS|SSIM|Error|error|Traceback" | tail -5
  echo "  Finished: $(date)"
  echo ""
}

echo "=== BASELINES ==="
run_exp "baseline_sr" deg=superres deg.factor=4
run_exp "baseline_inp" deg=inpainting deg.mask_type=random deg.mask_prob=0.9

echo "=== GRADIENT NORMALIZATION ==="
run_exp "gradnorm_residual_sr" deg=superres deg.factor=4 +algo.grad_norm_mode=residual
run_exp "gradnorm_residual_inp" deg=inpainting deg.mask_type=random deg.mask_prob=0.9 +algo.grad_norm_mode=residual
run_exp "gradnorm_clip1_sr" deg=superres deg.factor=4 +algo.grad_norm_mode=clip +algo.grad_clip_val=1.0
run_exp "gradnorm_clip1_inp" deg=inpainting deg.mask_type=random deg.mask_prob=0.9 +algo.grad_norm_mode=clip +algo.grad_clip_val=1.0
run_exp "gradnorm_unit_sr" deg=superres deg.factor=4 +algo.grad_norm_mode=unit
run_exp "gradnorm_unit_inp" deg=inpainting deg.mask_type=random deg.mask_prob=0.9 +algo.grad_norm_mode=unit

echo "=== DIFFSTATEGRAD ==="
run_exp "dsg99_sr" deg=superres deg.factor=4 +algo.diffstategrad=True +algo.dsg_var_cutoff=0.99
run_exp "dsg99_inp" deg=inpainting deg.mask_type=random deg.mask_prob=0.9 +algo.diffstategrad=True +algo.dsg_var_cutoff=0.99
run_exp "dsg95_sr" deg=superres deg.factor=4 +algo.diffstategrad=True +algo.dsg_var_cutoff=0.95
run_exp "dsg95_inp" deg=inpainting deg.mask_type=random deg.mask_prob=0.9 +algo.diffstategrad=True +algo.dsg_var_cutoff=0.95

echo "=== MULTI-SCALE ==="
run_exp "ms64_sr" deg=superres deg.factor=4 +algo.multiscale=True +algo.multiscale_res=64
run_exp "ms64_inp" deg=inpainting deg.mask_type=random deg.mask_prob=0.9 +algo.multiscale=True +algo.multiscale_res=64

echo "=== RESAMPLING ==="
run_exp "resample10_sr" deg=superres deg.factor=4 +algo.resample=resample +algo.resample_interval=10
run_exp "resample10_inp" deg=inpainting deg.mask_type=random deg.mask_prob=0.9 +algo.resample=resample +algo.resample_interval=10

echo "=== ALL DONE ==="
