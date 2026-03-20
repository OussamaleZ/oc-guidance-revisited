#!/bin/bash
# Test three speedup strategies on inpainting (FFHQ, 50 samples)
set -e

export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data
CKPT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/ckpts
EXP=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/ffhq/audit

COMMON="--config-name=ffhq256_uncond diffusion=ddpm classifier=none algo=ndtm \
    algo.denoise=False algo.sigma_y=0.0 algo.u_lr=0.01 algo.u_lr_scheduler=linear \
    algo.w_terminal=1.0 algo.w_score=zero algo.w_control=zero \
    algo.init_xT=guided algo.init_control=zero \
    algo.combine_fn.name=additive algo.combine_fn.gamma_t=4.0 \
    algo.log_jvp=False algo.eta=0.0 \
    deg=in2_random deg.mask_prob=0.9 deg.mask_count=1000 \
    loader=imagenet256_ddrm loader.batch_size=10 loader.num_workers=2 \
    dist.num_processes_per_node=1 \
    exp.t_start=0 exp.t_end=600 exp.num_steps=50 exp.seed=0 \
    exp.stride=ddpm_uniform exp.root=$EXP exp.name=samples \
    exp.ckpt_root=$CKPT exp.overwrite=True exp.use_wandb=False \
    exp.save_ori=True exp.save_deg=True exp.smoke_test=5"

echo "=== Test 1: Baseline NDTM M=2 no-reg (reference) ==="
echo "Started: $(date)"
python main.py $COMMON algo.M=2 \
    +algo.gauss_newton=False +algo.hybrid=False +algo.reuse_forward=False \
    dist.port=4001 exp.samples_root=inp_baseline_M2 2>&1 | grep "PSNR\|NFE"
echo "Finished: $(date)"
echo ""

echo "=== Test 2: Hybrid GN+backprop (threshold=0.5, M=2) ==="
echo "Started: $(date)"
python main.py $COMMON algo.M=2 \
    +algo.gauss_newton=False +algo.hybrid=True +algo.hybrid_threshold=0.5 \
    +algo.gn_lr=1.0 +algo.lam=0.0 +algo.reuse_forward=True \
    dist.port=4002 exp.samples_root=inp_hybrid_M2_t05 2>&1 | grep "PSNR\|NFE"
echo "Finished: $(date)"
echo ""

echo "=== Test 3: Hybrid GN+backprop (threshold=0.3, M=2) ==="
echo "Started: $(date)"
python main.py $COMMON algo.M=2 \
    +algo.gauss_newton=False +algo.hybrid=True +algo.hybrid_threshold=0.3 \
    +algo.gn_lr=1.0 +algo.lam=0.0 +algo.reuse_forward=True \
    dist.port=4003 exp.samples_root=inp_hybrid_M2_t03 2>&1 | grep "PSNR\|NFE"
echo "Finished: $(date)"
echo ""

echo "=== Test 4: NDTM M=1 no-reg (cheapest backprop) ==="
echo "Started: $(date)"
python main.py $COMMON algo.M=1 \
    +algo.gauss_newton=False +algo.hybrid=False +algo.reuse_forward=False \
    dist.port=4004 exp.samples_root=inp_M1 2>&1 | grep "PSNR\|NFE"
echo "Finished: $(date)"
echo ""

# Same tests on super-res
echo "=== Test 6: Super-res baseline M=5 no-reg ==="
echo "Started: $(date)"
python main.py $COMMON algo.M=5 algo.w_terminal=50.0 algo.eta=0.7 \
    algo.combine_fn.gamma_t=1.0 deg=superres deg.factor=4 \
    +algo.gauss_newton=False +algo.hybrid=False +algo.reuse_forward=False \
    dist.port=4006 exp.samples_root=sr_baseline_M5 2>&1 | grep "PSNR\|NFE"
echo "Finished: $(date)"
echo ""

echo "=== Test 7: Super-res full GN M=5 + reuse forward ==="
echo "Started: $(date)"
python main.py $COMMON algo.M=5 algo.w_terminal=50.0 algo.eta=0.7 \
    algo.combine_fn.gamma_t=1.0 deg=superres deg.factor=4 \
    +algo.gauss_newton=True +algo.hybrid=False +algo.reuse_forward=True \
    +algo.gn_lr=1.0 +algo.lam=0.0 \
    dist.port=4007 exp.samples_root=sr_gn_M5_reuse 2>&1 | grep "PSNR\|NFE"
echo "Finished: $(date)"
echo ""

echo "=== Test 8: Super-res GN M=1 + reuse (cheapest possible) ==="
echo "Started: $(date)"
python main.py $COMMON algo.M=1 algo.w_terminal=50.0 algo.eta=0.7 \
    algo.combine_fn.gamma_t=1.0 deg=superres deg.factor=4 \
    +algo.gauss_newton=True +algo.hybrid=False +algo.reuse_forward=True \
    +algo.gn_lr=1.0 +algo.lam=0.0 \
    dist.port=4008 exp.samples_root=sr_gn_M1_reuse 2>&1 | grep "PSNR\|NFE"
echo "Finished: $(date)"
echo ""

echo "All speedup tests complete!"
