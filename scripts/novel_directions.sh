#!/bin/bash
# Novel Directions Experiments — 50 samples each
# Tests 7 new directions on super-res and inpainting (FFHQ)
# Usage: CUDA_VISIBLE_DEVICES=3 bash scripts/novel_directions.sh [SMOKE] [BS]

SMOKE=${1:-5}
BS=${2:-10}

# SAFETY: Verify GPU assignment
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    echo "ERROR: CUDA_VISIBLE_DEVICES must be set! Aborting."
    exit 1
fi
echo "Using GPU: $CUDA_VISIBLE_DEVICES"

export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data
CKPT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/ckpts
EXP=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/ffhq/novel
PORT=6100

run_sr() {
    local name=$1; shift
    PORT=$((PORT + 1))
    echo ""; echo "=== [$name] Started: $(date) ==="
    python main.py --config-name=ffhq256_uncond diffusion=ddpm classifier=none algo=ndtm \
        algo.denoise=False algo.sigma_y=0.0 algo.u_lr=0.01 algo.u_lr_scheduler=linear \
        algo.w_terminal=50.0 algo.w_score=zero algo.w_control=zero \
        algo.init_xT=guided algo.init_control=zero algo.log_jvp=False algo.eta=0.7 algo.M=5 \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=1.0 algo.loss_type=proxy algo.plot_u=False \
        deg=superres deg.factor=4 \
        loader=imagenet256_ddrm loader.batch_size=$BS loader.num_workers=2 \
        dist.num_processes_per_node=1 dist.port=$PORT \
        exp.t_start=0 exp.t_end=600 exp.num_steps=50 exp.seed=0 exp.stride=ddpm_uniform \
        exp.root=$EXP exp.name=samples exp.ckpt_root=$CKPT \
        exp.samples_root=$name exp.overwrite=True exp.use_wandb=False \
        exp.save_ori=True exp.save_deg=True exp.smoke_test=$SMOKE \
        "$@" 2>&1 | grep -E "PSNR|Error|Traceback" || true
    echo "=== [$name] Finished: $(date) ==="
}

run_inp() {
    local name=$1; shift
    PORT=$((PORT + 1))
    echo ""; echo "=== [$name] Started: $(date) ==="
    python main.py --config-name=ffhq256_uncond diffusion=ddpm classifier=none algo=ndtm \
        algo.denoise=False algo.sigma_y=0.0 algo.u_lr=0.01 algo.u_lr_scheduler=linear \
        algo.w_terminal=1.0 algo.w_score=zero algo.w_control=zero \
        algo.init_xT=guided algo.init_control=zero algo.log_jvp=False algo.eta=0.0 algo.M=2 \
        algo.combine_fn.name=additive algo.combine_fn.gamma_t=4.0 algo.loss_type=proxy algo.plot_u=False \
        deg=in2_random deg.mask_prob=0.9 deg.mask_count=1000 \
        loader=imagenet256_ddrm loader.batch_size=$BS loader.num_workers=2 \
        dist.num_processes_per_node=1 dist.port=$PORT \
        exp.t_start=0 exp.t_end=600 exp.num_steps=50 exp.seed=0 exp.stride=ddpm_uniform \
        exp.root=$EXP exp.name=samples exp.ckpt_root=$CKPT \
        exp.samples_root=$name exp.overwrite=True exp.use_wandb=False \
        exp.save_ori=True exp.save_deg=True exp.smoke_test=$SMOKE \
        "$@" 2>&1 | grep -E "PSNR|Error|Traceback" || true
    echo "=== [$name] Finished: $(date) ==="
}

echo "============================================="
echo "NOVEL DIRECTIONS: SMOKE=$SMOKE BS=$BS GPU=$CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"
echo "============================================="

# BASELINES
run_sr  sr_baseline   '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
run_inp inp_baseline  '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'

# DIRECTION 1: RNDC
run_sr  sr_rndc_K0    '+algo.rndc=True' '+algo.rndc_K=0' '+algo.rndc_lam=0.0' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
run_sr  sr_rndc_K2    '+algo.rndc=True' '+algo.rndc_K=2' '+algo.rndc_lam=0.0' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
run_inp inp_rndc_K0   '+algo.rndc=True' '+algo.rndc_K=0' '+algo.rndc_lam=0.0' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
run_inp inp_rndc_K1   '+algo.rndc=True' '+algo.rndc_K=1' '+algo.rndc_lam=0.0' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
run_inp inp_rndc_K2   '+algo.rndc=True' '+algo.rndc_K=2' '+algo.rndc_lam=0.0' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
run_inp inp_rndc_K3   '+algo.rndc=True' '+algo.rndc_K=3' '+algo.rndc_lam=0.0' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'

# DIRECTION 2: ANNEALED w_T
run_sr  sr_anneal_linear    '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=linear'
run_sr  sr_anneal_cosine    '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=cosine'
run_sr  sr_anneal_thresh50  '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=threshold_0.5'
run_sr  sr_anneal_thresh25  '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=threshold_0.25'
run_inp inp_anneal_linear   '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=linear'
run_inp inp_anneal_cosine   '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=cosine'
run_inp inp_anneal_thresh50 '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=threshold_0.5'

# DIRECTION 3: ENSEMBLE
run_inp inp_ensemble_K3_M2  '+algo.rndc=False' '+algo.ensemble=True' '+algo.ensemble_K=3' '+algo.ensemble_M=2' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
run_inp inp_ensemble_K2_M3  '+algo.rndc=False' '+algo.ensemble=True' '+algo.ensemble_K=2' '+algo.ensemble_M=3' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
run_sr  sr_ensemble_K3_M2   '+algo.rndc=False' '+algo.ensemble=True' '+algo.ensemble_K=3' '+algo.ensemble_M=2' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'

# DIRECTION 4: BRIDGE / RANDOM INIT
run_inp inp_bridge      algo.init_xT=bridge '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
run_inp inp_random_init algo.init_xT=random '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
run_sr  sr_random_init  algo.init_xT=random '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'

# DIRECTION 6: ETA SWEEP (inpainting)
for ETA in 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7; do
    run_inp "inp_eta_${ETA}" algo.eta=$ETA '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=False' '+algo.wt_schedule=constant'
done

# DIRECTION 7: ADAPTIVE M
run_sr  sr_adaptive_M10_t001  algo.M=10 '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=True' '+algo.adaptive_M_threshold=0.01' '+algo.wt_schedule=constant'
run_sr  sr_adaptive_M10_t01   algo.M=10 '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=True' '+algo.adaptive_M_threshold=0.1' '+algo.wt_schedule=constant'
run_inp inp_adaptive_M5_t001  algo.M=5  '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=True' '+algo.adaptive_M_threshold=0.01' '+algo.wt_schedule=constant'
run_inp inp_adaptive_M5_t01   algo.M=5  '+algo.rndc=False' '+algo.ensemble=False' '+algo.adaptive_M=True' '+algo.adaptive_M_threshold=0.1' '+algo.wt_schedule=constant'

echo ""
echo "============================================="
echo "DONE. End: $(date)"
echo "============================================="
echo ""
echo "=== RESULTS ==="
find $EXP -name results.csv -exec sh -c 'echo "$(dirname {} | sed "s|.*novel/||"): $(tail -1 {})"' \; | sort
