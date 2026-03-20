#!/bin/bash
# Part 5C: Corrected vs paper formula comparison
# Random inpainting 90% on FFHQ
# Runs three variants:
#   1. Paper weights (w_score=ddim, w_control=ddim) with proxy loss
#   2. Corrected weights (w_score=ddim_corrected, w_control=ddim_corrected) with proxy loss
#   3. Direct loss (actual KL, no proxy upper bound)

exp_root=${DATA_ROOT}/exps/ffhq/corrected_formula/random_inp/
ROOT_DIR=$(pwd)
ckpt_root=${ROOT_DIR}/ckpts
save_deg=True
save_ori=True
smoke_test=50
batch_size=5

config_name=ffhq256_uncond
loader=imagenet256_ddrm
num_workers=0
num_gpus=1

# Paper hyperparams from Table 9 (FFHQ random inpainting)
M=2
eta=0.2
gamma=4.0
t_end=500
diffusion_steps=50
u_lr=0.01
w_terminal=1.0
deg_file=in2_random
mask_prob=0.9
sigma_y=0.005

# Variant 1: Paper weights (w_score=ddim, w_control=ddim, proxy loss)
# Note: the paper uses w_score=zero, w_control=zero for FFHQ inpainting
# But for this comparison we use ddim weights to test the correction factor
variants=(
    "paper_ddim_weights:ddim:ddim:proxy"
    "corrected_ddim_weights:ddim_corrected:ddim_corrected:proxy"
    "direct_loss:zero:zero:direct"
    "paper_no_reg:zero:zero:proxy"
)

for variant_str in "${variants[@]}"; do
    IFS=':' read -r variant_name w_score w_control loss_type <<< "$variant_str"

    samples_root=\"ndtm_${variant_name}_M=${M}_gamma=${gamma}_eta=${eta}_steps=${diffusion_steps}\"

    RANDOM_PORT=$((8000 + RANDOM % 1000))
    echo "=== Running variant: ${variant_name} (w_score=${w_score}, w_control=${w_control}, loss=${loss_type}) ==="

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
        algo.loss_type=$loss_type \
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

    echo "=== Variant ${variant_name} completed ==="
done
