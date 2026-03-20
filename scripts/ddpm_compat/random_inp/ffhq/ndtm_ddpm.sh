#!/bin/bash
# Track B: DDPM compatibility test
# NDTM with eta=1.0 (full DDPM noise), T=1000 steps
# Random inpainting 90% on FFHQ
# Question: is NDTM well adapted to the stochastic DDPM sampler?

exp_root=${DATA_ROOT}/exps/ffhq/ddpm_compat/random_inp/
ROOT_DIR=$(pwd)
ckpt_root=${ROOT_DIR}/ckpts
save_deg=True
save_ori=True
smoke_test=10
batch_size=5

config_name=ffhq256_uncond
loader=imagenet256_ddrm
num_workers=0
num_gpus=1

# DDPM settings: eta=1.0, T=1000
eta=1.0
diffusion_steps=1000
t_end=999
M=2
gamma=4.0
u_lr=0.01
w_terminal=1.0
deg_file=in2_random
mask_prob=0.9
sigma_y=0.005

# Test with paper's w_score/w_control settings (zero for FFHQ)
# and also with ddim weights to check coefficient behavior
variants=(
    "no_reg:zero:zero"
    "ddim_weights:ddim:ddim"
)

for variant_str in "${variants[@]}"; do
    IFS=':' read -r variant_name w_score w_control <<< "$variant_str"

    samples_root=\"ndtm_ddpm_${variant_name}_M=${M}_gamma=${gamma}_steps=${diffusion_steps}\"

    RANDOM_PORT=$((8000 + RANDOM % 1000))
    echo "=== NDTM DDPM compat: ${variant_name} ==="

    python main.py \
        --config-name=$config_name \
        diffusion=ddpm \
        classifier=none \
        algo=ndtm \
        algo.denoise=False \
        algo.M=$M \
        algo.sigma_y=$sigma_y \
        algo.u_lr=$u_lr \
        algo.u_lr_scheduler=linear \
        algo.eta=$eta \
        algo.w_terminal=$w_terminal \
        algo.w_score=$w_score \
        algo.w_control=$w_control \
        algo.init_xT=guided \
        algo.init_control=zero \
        algo.combine_fn.name=additive \
        algo.combine_fn.gamma_t=$gamma \
        deg=${deg_file} \
        deg.mask_prob=$mask_prob \
        deg.mask_count=1000 \
        loader=$loader \
        loader.batch_size=$batch_size \
        loader.num_workers=$num_workers \
        dist.num_processes_per_node=$num_gpus \
        dist.port=$RANDOM_PORT \
        exp.t_start=0 \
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

    echo "=== ${variant_name} completed ==="
done
