#!/bin/bash
# Fair comparison: DPS on random inpainting (FFHQ)
# MATCHED settings with NDTM: same eta=0.2, same T=50 steps, same t_end=500,
# same seeds, same images, same initialization (guided from H_pinv(y))
#
# DPS has 1 gradient step per diffusion step (inherent to the method).
# NDTM has M=2 inner Adam steps per diffusion step.
# This isolates the effect of the guidance mechanism.

exp_root=${DATA_ROOT}/exps/ffhq/fair_comparison/random_inp/
ROOT_DIR=$(pwd)
ckpt_root=${ROOT_DIR}/ckpts
save_deg=True
save_ori=True
smoke_test=100
batch_size=5

config_name=ffhq256_uncond
loader=imagenet256_ddrm
num_workers=0
num_gpus=1

algo_name=dps
eta=0.2
t_end=500
diffusion_steps=50
grad_term_weight=1.0
sigma_y=0.005
deg_file=in2_random

samples_root=\"dps_eta=${eta}_grad_weight=${grad_term_weight}_steps=${diffusion_steps}_tend=${t_end}\"

RANDOM_PORT=$((8000 + RANDOM % 1000))

python main.py \
    --config-name=$config_name \
    diffusion=ddpm \
    classifier=none \
    algo=$algo_name \
    algo.eta=$eta \
    algo.sigma_y=$sigma_y \
    algo.grad_term_weight=$grad_term_weight \
    deg=$deg_file \
    deg.mask_prob=0.9 \
    deg.mask_count=1000 \
    loader=$loader \
    loader.batch_size=$batch_size \
    loader.num_workers=$num_workers \
    dist.num_processes_per_node=$num_gpus \
    dist.port=$RANDOM_PORT \
    exp.t_start=0 \
    exp.t_end=$t_end \
    exp.num_steps=$diffusion_steps \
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
